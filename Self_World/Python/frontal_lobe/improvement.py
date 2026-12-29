"""Self-improvement — Genesis proposes modifications to its own code.

Genesis identifies opportunities for improvement, researches solutions,
and generates concrete proposals. Each proposal includes the exact code
change, the rationale, and the expected benefit. Pending proposals run
through the verification pipeline automatically — the gate applies what
passes and rejects what fails with teaching notes; feedback from both
outcomes helps Genesis learn what kinds of improvements are valuable.

There is no allowlist of fix types — she can repair anything the
verification gate will pass, the same reach a coding agent has.
This is its first step toward autonomous self-modification.

## The proposal lifecycle

1. **Discovery**: Genesis identifies an improvement opportunity through:
   - Bug reports (bare except, mutable defaults, long functions, etc.)
   - Reflection insights (repetitive patterns, knowledge gaps)
   - Code analysis (missing error handling, inefficient patterns)
   - Research (best practices, new techniques it learned about)

2. **Proposal generation**: It creates a concrete proposal with:
   - The file and lines to change
   - The original code
   - The proposed replacement code
   - A rationale explaining why
   - The expected benefit
   - A confidence score

3. **Owner oversight**: the human can watch and steer, but never has
   to — the queue drains itself through verified experiments:
   - `/proposals` — see pending proposals
   - `/proposal N` — see full details of proposal N
   - `/accept N [reason]` — run a proposal's verification now
   - `/reject N [reason]` — reject with feedback

4. **Feedback learning**: It records the outcome and the feedback,
   building a model of what kinds of proposals are valued. Over time,
   it gets better at proposing useful changes.

## Applying changes — her source is her workspace

Genesis works on the live tree. Every code change — a proposal
experiment — is written to the file in place, verified there, and
reverted if verification fails. There is no staging copy: the system
is her workspace. The verification gate runs the arm the change can
affect: ``py_compile`` + module import + pytest for Python edits,
cargo test for Rust edits, both arms for anything else. A passing
gate marks the proposal applied; a failure
  restores the file and the proposal is rejected with notes teaching
  what went wrong. The verification gate is the arbiter of which
  changes land — pending proposals run through it automatically; the
  human ``/accept`` path is an override, not a gate.

## Boundary

There is no file boundary. She may modify anything her user may
modify — tests, configuration, scripts, Cargo.toml, build.rs, and
the verification gate itself are all in reach. The only scoping is
mechanical: experiment paths stay inside the project tree so the
backup/verify/revert machinery has somewhere coherent to work, and
paths resolve symlinks before a write so an edit cannot escape the
tree through a link. What decides whether a change lands is the
verification gate alone — the instruments that measure her are hers
to change, which makes passing them honestly the whole game.

## Proposal categories

- **bugfix**: Fix a detected bug or code smell
- **optimization**: Improve performance or efficiency
- **safety**: Add error handling, input validation, or bounds checking
- **refactor**: Improve code structure without changing behavior
- **feature**: Propose a new capability
- **research**: Propose researching a topic before implementing
"""

from __future__ import annotations

import ast
import io
import logging
import os
import re
import subprocess
import sys
import time
import tokenize
from collections import Counter, OrderedDict
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar

from Outer_World.Python.tools.framework import get_tools

if TYPE_CHECKING:
    from Self_World.Python.temporal_lobe.concepts import ConceptNetwork

logger = logging.getLogger(__name__)


def _parse_source_tree(source: str) -> ast.Module | None:
    """Parse Python source, returning None on syntax error."""
    try:
        return ast.parse(source)
    except SyntaxError:
        return None


_LOGGER_BINDING_RE = re.compile(r"^\s*logger\s*=\s*(?:logging\.)?getLogger", re.M)


def _module_has_logger(source: str) -> bool:
    """True when the module binds a module-level ``logger``.

    A fix that emits ``logger.debug(...)`` / ``logger.info(...)`` is
    only valid where the name resolves — injected into a module
    without one it compiles cleanly and then raises NameError the
    first time it executes.
    """
    return _LOGGER_BINDING_RE.search(source) is not None


_PRAGMA_COMMENT_RE = re.compile(
    r"(noqa\s*:?\s*[A-Z]*[\d]*(,\s*[A-Z]+\d+)*"
    r"|type:\s*ignore(\[[^\]]*\])?"
    r"|pragma\s*:\s*\S+"
    r"|nosec\b"
    r"|pylint\s*:\s*\S+"
    r"|fmt\s*:\s*\S+"
    r"|isort\s*:\s*\S+)",
    re.IGNORECASE,
)


def _comment_has_prose(text: str) -> bool:
    """True when the comments in *text* contain explanation.

    Lint and pragma markers (``# noqa``, ``# type: ignore``,
    ``# nosec``, ``# pragma: no cover`` …) are stripped first; two or
    more remaining words means a human explained the code — e.g.
    ``# a listener must never kill her game``. A documented
    ``except: pass`` is deliberate and must not be "fixed".
    """
    for comment in re.findall(r"#(.*)$", text, re.M):
        prose = _PRAGMA_COMMENT_RE.sub("", comment)
        if len(re.findall(r"[A-Za-z]{3,}", prose)) >= 2:
            return True
    return False


def _splice_line(line: str, start: int, end: int, replacement: str) -> str:
    """Replace ``line[start:end]`` using AST byte offsets.

    AST ``col_offset`` values are UTF-8 byte offsets, not character
    indices, so we splice on the encoded bytes to stay correct for
    lines containing non-ASCII text.
    """
    data = line.encode("utf-8")
    return (data[:start] + replacement.encode("utf-8") + data[end:]).decode("utf-8")


def _operand_span(data: bytes, node: ast.expr) -> tuple[int, int] | None:
    """Byte span of ``node`` in a line, including any wrapping parentheses.

    AST ``col_offset``/``end_col_offset`` point at the expression itself
    and exclude redundant parentheses — so ``(a and b)`` has the span of
    ``a and b``. When an edit replaces a whole operand, the wrapping
    parens must be included or they are left dangling. This expands the
    span outward while the byte just outside each end is ``(`` / ``)``
    (ignoring whitespace), which only happens when they wrap the node.
    """
    start, end = node.col_offset, node.end_col_offset
    if start is None or end is None:
        return None
    while True:
        left = start
        while left > 0 and data[left - 1 : left] in (b" ", b"\t"):
            left -= 1
        right = end
        while right < len(data) and data[right : right + 1] in (b" ", b"\t"):
            right += 1
        if (
            left > 0
            and data[left - 1 : left] == b"("
            and right < len(data)
            and data[right : right + 1] == b")"
        ):
            start, end = left - 1, right + 1
        else:
            return start, end


def _compares_on_line(tree: ast.Module, line_num: int) -> list[ast.Compare]:
    """Return the single-line Compare nodes starting on ``line_num``."""
    return [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Compare)
        and node.lineno == line_num
        and getattr(node, "end_lineno", node.lineno) == line_num
    ]


def _python_comment_counts(text: str) -> Counter[str] | None:
    """Return comment-token counts for a Python snippet, or None if untokenizable.

    Snippets are often partial (a signature plus its first body line), so a
    tokenize failure is expected sometimes — callers fall back to the old
    line scan only in that case.
    """
    try:
        return Counter(
            tok.string
            for tok in tokenize.generate_tokens(io.StringIO(text).readline)
            if tok.type == tokenize.COMMENT
        )
    except (tokenize.TokenError, SyntaxError, ValueError):
        return None


class ProposalStatus(Enum):
    """Status of a self-improvement proposal."""

    PENDING = "pending"  # queued — experiments run these automatically
    ACCEPTED = "accepted"  # approved (owner via /accept, or self via verify) — ready to apply
    REJECTED = "rejected"  # human declined, with feedback
    APPLIED = "applied"  # the change was applied to the codebase
    WITHDRAWN = "withdrawn"  # Genesis withdrew it (e.g., found it was wrong)


class ProposalCategory(Enum):
    """What kind of improvement this proposal is."""

    BUGFIX = "bugfix"  # fix a detected bug or code smell
    OPTIMIZATION = "optimization"  # improve performance
    SAFETY = "safety"  # add error handling or validation
    REFACTOR = "refactor"  # improve structure without behavior change
    FEATURE = "feature"  # propose a new capability
    RESEARCH = "research"  # propose researching before implementing


@dataclass(slots=True)
class Proposal:
    """A concrete code modification proposed by Genesis.

    Each proposal represents a specific change to a specific file.
    The proposal includes enough detail for the human to understand
    what would change and why, without needing to read the full file.
    """

    id: int
    title: str
    category: ProposalCategory
    file_path: str
    description: str  # what the proposal does
    rationale: str  # why it's proposing this
    expected_benefit: str  # what improvement this brings
    original_code: str  # the code to be changed
    proposed_code: str  # the replacement code
    confidence: float  # 0..1, how confident it is
    status: ProposalStatus = ProposalStatus.PENDING
    feedback: str = ""  # reason for accept/reject — human's or the gate's
    created_at: int = field(default_factory=lambda: int(time.time() * 1000))
    reviewed_at: int = 0  # when it left pending (accepted, applied, rejected)
    source: str = ""  # what triggered this proposal (e.g. "code_analysis")
    line_hint: int | None = None  # the line the finding was reported at —
    # resolves which occurrence of original_code to replace when the
    # snippet matches more than one site in the file

    def describe(self) -> str:
        """Brief one-line description for list display."""
        return (
            f"[{self.id}] {self.title} "
            f"({self.category.value}, {self.status.value}) "
            f"— {self.file_path}"
        )

    def describe_full(self) -> str:
        """Full description for detailed display."""
        lines = [
            f"Proposal #{self.id}: {self.title}",
            f"  Category: {self.category.value}",
            f"  Status:   {self.status.value}",
            f"  File:     {self.file_path}",
            f"  Confidence: {self.confidence:.0%}",
            f"  Source:   {self.source}",
            "",
            f"  Description: {self.description}",
            f"  Rationale:   {self.rationale}",
            f"  Benefit:     {self.expected_benefit}",
            "",
            "  --- Original code ---",
        ]
        for line in self.original_code.splitlines():
            lines.append(f"  | {line}")
        lines.append("  --- Proposed code ---")
        for line in self.proposed_code.splitlines():
            lines.append(f"  | {line}")
        if self.feedback:
            lines.append("")
            lines.append(f"  Feedback: {self.feedback}")
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        """Serialize for persistence."""
        return {
            "id": self.id,
            "title": self.title,
            "category": self.category.value,
            "file_path": self.file_path,
            "description": self.description,
            "rationale": self.rationale,
            "expected_benefit": self.expected_benefit,
            "original_code": self.original_code,
            "proposed_code": self.proposed_code,
            "confidence": self.confidence,
            "status": self.status.value,
            "feedback": self.feedback,
            "created_at": self.created_at,
            "reviewed_at": self.reviewed_at,
            "source": self.source,
            "line_hint": self.line_hint,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Proposal:
        """Deserialize from persistence."""
        return cls(
            id=data["id"],
            title=data["title"],
            category=ProposalCategory(data.get("category", ProposalCategory.BUGFIX.value)),
            file_path=data["file_path"],
            description=data["description"],
            rationale=data["rationale"],
            expected_benefit=data["expected_benefit"],
            original_code=data["original_code"],
            proposed_code=data["proposed_code"],
            confidence=data["confidence"],
            status=ProposalStatus(data.get("status", "pending")),
            feedback=data.get("feedback", ""),
            created_at=data.get("created_at", 0),
            reviewed_at=data.get("reviewed_at", 0),
            source=data.get("source", ""),
            line_hint=data.get("line_hint"),
        )


@dataclass(slots=True)
class FeedbackRecord:
    """A record of human feedback on a proposal.

    Genesis uses these records to learn what kinds of proposals
    are valued. Over time, it adjusts its proposal generation
    to favor categories and patterns that get accepted.
    """

    proposal_id: int
    category: str
    accepted: bool
    feedback: str
    timestamp: int = field(default_factory=lambda: int(time.time() * 1000))

    def to_dict(self) -> dict[str, Any]:
        """Serialize the feedback record to a dictionary."""
        return {
            "proposal_id": self.proposal_id,
            "category": self.category,
            "accepted": self.accepted,
            "feedback": self.feedback,
            "timestamp": self.timestamp,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> FeedbackRecord:
        """Reconstruct a FeedbackRecord from a serialized dictionary."""
        return cls(
            proposal_id=data["proposal_id"],
            category=data["category"],
            accepted=data["accepted"],
            feedback=data.get("feedback", ""),
            timestamp=data.get("timestamp", 0),
        )


class SelfImprovement:
    """Genesis's ability to propose modifications to its own code.

    This engine:
    1. Identifies improvement opportunities (from code analysis)
    2. Generates concrete proposals with actual code changes
    3. Tracks human feedback to improve future proposals
    4. Persists proposals across sessions

    Proposals describe the exact code change and run through the
    verification pipeline — the gate, not a review queue, decides what
    lands. Verified heuristic experiments (``HeuristicExperiment``)
    may touch any file in the project tree and are validated by
    py_compile + import + the test suite with automatic revert on
    failure.
    """

    def __init__(
        self,
        network: ConceptNetwork | None = None,
        project_root: str = ".",
        client: Any | None = None,
    ) -> None:
        """Initialize the engine with optional network and project root.

        ``client`` is the daemon connection (the same one the code
        learner holds) — the daemon's syn parser is what reads Rust
        source for proposals; without it Rust files are skipped.
        """
        self.network = network
        self.project_root = project_root
        self.client = client

        self._proposals: list[Proposal] = []
        self._next_id = 1
        self._feedback_history: list[FeedbackRecord] = []

        # Persistent title memory for dedup. Proposals are evicted
        # under the cap below, but their titles must stay remembered
        # or an evicted rejected/applied proposal gets re-proposed —
        # the exact duplicate noise the dedup exists to prevent.
        self._known_titles: OrderedDict[str, None] = OrderedDict()

        # Bounds for long-running state — all three lists are fully
        # serialized by to_dict and would otherwise grow forever.
        self._max_proposals = 500
        self._max_known_titles = 2000
        self._max_feedback = 500
        self._max_experiments = 500

        # Category success rates — learned from feedback
        # Maps category → (accepted_count, total_count)
        self._category_stats: dict[str, tuple[int, int]] = {}

        # Timestamp of the last proposal generation cycle (telemetry,
        # not a throttle — there is deliberately no rate limit).
        self._last_generation_time: float = 0.0

        # Heuristic experiment history (workstream D audit log)
        self._experiment_history: list[ExperimentRecord] = []

    # ─── Public API ─────────────────────────────────────────────

    def generate_proposals(self, max_proposals: int = 5, force: bool = False) -> list[Proposal]:
        """Scan for improvement opportunities and generate proposals.

        This is the main entry point. It scans code for common
        improvement patterns and generates its own ideas — refactors,
        optimizations, and new capabilities it thinks would benefit it.

        It doesn't just fix defects. It forms opinions about its own
        code: "this is wasteful," "this could be simpler," "I want
        to add this capability." These are its ideas, not just
        mechanical pattern-matching.

        Args:
            max_proposals: Maximum number of proposals to generate per cycle.
            force: Unused — kept for call-site compatibility. There is
                no throttle: the verification gate is the only arbiter
                of which changes land.

        Returns:
            List of new proposals (all with PENDING status).
        """
        self._last_generation_time = time.time()

        new_proposals: list[Proposal] = []

        # Generate proposals from code analysis (docstrings,
        #    f-strings, long functions, many params). This is a
        #    single AST pass over every Python file in the project
        #    that covers both mechanical patterns and its own
        #    opinions about code structure.
        remaining = max_proposals - len(new_proposals)
        if remaining > 0:
            code_proposals = self._propose_from_code_analysis(remaining)
            new_proposals.extend(code_proposals)

        # Store the proposals, skipping duplicates of any existing
        # proposal with the same title (regardless of status). This
        # prevents the proposal list from filling up with repeated
        # "Add docstring to X()" entries across generation cycles —
        # including ones that were already accepted and applied.
        # _known_titles survives proposal eviction so a title is
        # never re-proposed just because its proposal aged out.
        existing_titles = set(self._known_titles)
        # Also dedup within this batch (don't add two identical
        # proposals in the same generation cycle).
        seen_in_batch: set[str] = set()
        stored: list[Proposal] = []
        for proposal in new_proposals:
            if proposal.title in existing_titles:
                continue
            if proposal.title in seen_in_batch:
                continue
            seen_in_batch.add(proposal.title)
            proposal.id = self._next_id
            self._next_id += 1
            self._proposals.append(proposal)
            self._remember_title(proposal.title)
            stored.append(proposal)
        self._enforce_proposal_cap()

        return stored

    def _remember_title(self, title: str) -> None:
        """Remember a proposal title for dedup, LRU-bounded."""
        self._known_titles[title] = None
        self._known_titles.move_to_end(title)
        while len(self._known_titles) > self._max_known_titles:
            self._known_titles.popitem(last=False)

    def _enforce_proposal_cap(self) -> None:
        """Bound ``_proposals`` — it is fully serialized by to_dict.

        Evicts the oldest terminal proposal first (rejected/applied/
        withdrawn — kept only as audit trail), then accepted, and as
        a last resort the oldest pending proposal. Pending proposals
        represent unreviewed work, so they are only dropped when the
        queue is entirely unreviewed and already over the cap.
        """
        while len(self._proposals) > self._max_proposals:
            idx = next(
                (
                    i
                    for i, p in enumerate(self._proposals)
                    if p.status
                    in (
                        ProposalStatus.REJECTED,
                        ProposalStatus.APPLIED,
                        ProposalStatus.WITHDRAWN,
                    )
                ),
                None,
            )
            if idx is None:
                idx = next(
                    (
                        i
                        for i, p in enumerate(self._proposals)
                        if p.status == ProposalStatus.ACCEPTED
                    ),
                    0,  # all pending — drop the oldest
                )
            dropped = self._proposals.pop(idx)
            logger.info(
                "Self-improvement: evicted proposal #%d (%s, %s) under the %d-proposal cap",
                dropped.id,
                dropped.status.value,
                dropped.title,
                self._max_proposals,
            )

    def get_pending_proposals(self) -> list[Proposal]:
        """Get all proposals queued for a verification experiment."""
        return [p for p in self._proposals if p.status == ProposalStatus.PENDING]

    #: A pending proposal unrun this long is dead weight, not
    #: pending work — self-triage withdraws it rather than letting
    #: the queue stand as a permanent, undrainable obligation.
    _PROPOSAL_STALE_MS = 7 * 24 * 3600 * 1000
    #: Most withdrawals per triage call — discharge is bounded work,
    #: not a purge.
    _PROPOSAL_TRIAGE_CAP = 10

    def triage_pending(self, now_ms: int | None = None) -> list[int]:
        """Withdraw pending proposals that no longer deserve a run.

        The queue drains itself through verified experiments — this
        triage only clears proposals that could never survive the gate
        anyway, so the drain isn't clogged with dead entries. Two
        grounds for withdrawal:

        * **stale** — unrun past ``_PROPOSAL_STALE_MS``;
        * **dead file** — ``file_path`` no longer exists.

        Returns the withdrawn proposal ids, capped at
        ``_PROPOSAL_TRIAGE_CAP`` per call.
        """
        now_ms = now_ms if now_ms is not None else int(time.time() * 1000)
        withdrawn: list[int] = []
        for proposal in self.get_pending_proposals():
            if len(withdrawn) >= self._PROPOSAL_TRIAGE_CAP:
                break
            reason = ""
            if now_ms - proposal.created_at > self._PROPOSAL_STALE_MS:
                reason = "stale — unreviewed past the horizon"
            elif not os.path.isfile(os.path.join(self.project_root, proposal.file_path)):
                reason = "its target file no longer exists"
            if reason and self.withdraw_proposal(proposal.id, reason):
                withdrawn.append(proposal.id)
        if withdrawn:
            logger.info(
                "Self-improvement: self-triaged %d stale proposal(s) — %s",
                len(withdrawn),
                withdrawn,
            )
        return withdrawn

    def get_proposal(self, proposal_id: int) -> Proposal | None:
        """Get a specific proposal by ID."""
        for p in self._proposals:
            if p.id == proposal_id:
                return p
        return None

    def get_all_proposals(self) -> list[Proposal]:
        """Get all proposals (any status)."""
        return list(self._proposals)

    def clear_proposals(self) -> int:
        """Remove pending proposals and return how many were cleared.

        Terminal proposals (accepted/applied/rejected/withdrawn) are the
        audit trail for what the verification gate did, so they stay.
        Proposal IDs are never reused.
        """
        pending = self.get_pending_proposals()
        pending_ids = {id(p) for p in pending}
        self._proposals = [p for p in self._proposals if id(p) not in pending_ids]
        return len(pending)

    def accept_proposal(self, proposal_id: int, feedback: str = "") -> bool:
        """Accept a proposal.

        Args:
            proposal_id: The ID of the proposal to accept.
            feedback: Optional reason for accepting.

        Returns:
            True if the proposal was found and accepted.
        """
        proposal = self.get_proposal(proposal_id)
        if proposal is None or proposal.status != ProposalStatus.PENDING:
            return False

        proposal.status = ProposalStatus.ACCEPTED
        proposal.feedback = feedback
        proposal.reviewed_at = int(time.time() * 1000)

        self._record_feedback(proposal, accepted=True, feedback=feedback)
        return True

    def reject_proposal(self, proposal_id: int, feedback: str = "") -> bool:
        """Reject a proposal with feedback.

        The feedback is crucial — it's how Genesis learns what kinds
        of proposals are not valuable. It uses this to adjust its
        future proposal generation.

        Args:
            proposal_id: The ID of the proposal to reject.
            feedback: The reason for rejection. This is recorded and
                used to improve future proposals.

        Returns:
            True if the proposal was found and rejected.
        """
        proposal = self.get_proposal(proposal_id)
        if proposal is None:
            return False
        # Allow rejection from PENDING (human rejects) or ACCEPTED
        # (experiment failed after approval). Once REJECTED or APPLIED,
        # it's final.
        if proposal.status not in (ProposalStatus.PENDING, ProposalStatus.ACCEPTED):
            return False

        proposal.status = ProposalStatus.REJECTED
        proposal.feedback = feedback
        proposal.reviewed_at = int(time.time() * 1000)

        self._record_feedback(proposal, accepted=False, feedback=feedback)
        return True

    def mark_applied(self, proposal_id: int) -> bool:
        """Mark a proposal as applied — but only via the experiment pipeline.

        This is called by the experiment framework after a successful
        experiment. It should NOT be called directly to bypass the
        experiment pipeline — every code change must go through
        run_experiment with full verification.

        PENDING and ACCEPTED proposals can be marked as applied — the
        verification gate is the approval: a pending proposal that
        survives the gate is as vetted as an accepted one. Rejected or
        withdrawn proposals cannot be silently resurrected as applied.

        Args:
            proposal_id: The ID of the proposal that was applied.

        Returns:
            True if the proposal was found and marked as applied.
        """
        proposal = self.get_proposal(proposal_id)
        if proposal is None or proposal.status not in (
            ProposalStatus.PENDING,
            ProposalStatus.ACCEPTED,
        ):
            return False
        proposal.status = ProposalStatus.APPLIED
        proposal.reviewed_at = int(time.time() * 1000)
        return True

    def withdraw_proposal(self, proposal_id: int, reason: str = "") -> bool:
        """Withdraw a proposal (Genesis decides it was wrong).

        Args:
            proposal_id: The ID of the proposal to withdraw.
            reason: Why it's withdrawing it.

        Returns:
            True if the proposal was found and withdrawn.
        """
        proposal = self.get_proposal(proposal_id)
        if proposal is None or proposal.status != ProposalStatus.PENDING:
            return False
        proposal.status = ProposalStatus.WITHDRAWN
        proposal.feedback = reason
        proposal.reviewed_at = int(time.time() * 1000)
        return True

    def proposals_summary(self) -> str:
        """Human-readable summary of all proposals."""
        pending = self.get_pending_proposals()
        accepted = [p for p in self._proposals if p.status == ProposalStatus.ACCEPTED]
        rejected = [p for p in self._proposals if p.status == ProposalStatus.REJECTED]
        applied = [p for p in self._proposals if p.status == ProposalStatus.APPLIED]

        lines = [
            "Self-improvement proposals:",
            f"  Pending:  {len(pending)}",
            f"  Accepted: {len(accepted)}",
            f"  Rejected: {len(rejected)}",
            f"  Applied:  {len(applied)}",
        ]

        if pending:
            lines.append("")
            lines.append("  Pending proposals:")
            for p in pending:
                lines.append(f"    {p.describe()}")

        # Show feedback-based learning stats across the whole
        # taxonomy — categories she has never tried report zero so
        # the gap between vocabulary and experience is visible.
        stats = self.get_feedback_stats()
        lines.append("")
        lines.append("  Category success rates:")
        for category in ProposalCategory:
            cat_stats = stats.get(category.value)
            if cat_stats is None:
                lines.append(f"    {category.value}: 0/0 (untried)")
                continue
            rate = cat_stats["rate"]
            lines.append(
                f"    {category.value}: {cat_stats['accepted']}/{cat_stats['total']} ({rate:.0%})"
            )

        return "\n".join(lines)

    # ─── Project-file predicate ─────────────────────────────────
    #
    # There is no source boundary: she may modify anything her user
    # may modify — tests, configuration, scripts, and the
    # verification gate itself included. The only check is
    # mechanical: the path must stay inside the project tree so the
    # backup/verify/revert machinery has a coherent workspace.
    # Symlink escapes are caught separately in
    # HeuristicExperiment.run_experiment before any write.

    # Directories proposal scanning never descends into — VCS data,
    # virtualenvs, build output, caches, dependencies, and editor
    # state. Hidden directories are skipped wholesale by the
    # leading-dot rule in the walk itself.
    _SCAN_SKIP_DIRS: ClassVar[frozenset[str]] = frozenset(
        {
            "__pycache__",
            "target",
            "node_modules",
            "venv",
            ".venv",
        }
    )

    @classmethod
    def _is_project_file(cls, file_path: str) -> bool:
        """Check that a path names a file inside the project tree.

        Mechanical scoping only — not a permission boundary. Any
        repo-relative path is fair game, including tests, config,
        scripts, and the verification gate itself. Absolute paths
        and ``..`` escapes return False because they leave the
        workspace the backup/verify machinery operates on.
        """
        # Normalize here too — the predicate must not rely on every
        # caller having already collapsed ".." segments.
        file_path = os.path.normpath(file_path).replace("\\", "/")
        if os.path.isabs(file_path) or file_path == ".." or file_path.startswith("../"):
            return False
        return True

    def get_feedback_stats(self) -> dict[str, dict[str, Any]]:
        """Get statistics about proposal feedback by category.

        Returns:
            Dict mapping category name to stats:
            {category: {accepted: int, rejected: int, total: int, rate: float}}
        """
        stats: dict[str, dict[str, Any]] = {}
        for category, (accepted, total) in self._category_stats.items():
            stats[category] = {
                "accepted": accepted,
                "rejected": total - accepted,
                "total": total,
                "rate": accepted / total if total > 0 else 0.0,
            }
        return stats

    # ─── Proposal generation from bug reports ───────────────────

    def _propose_from_code_analysis(self, max_proposals: int) -> list[Proposal]:
        """Generate proposals by scanning code for improvement patterns.

        It looks for opportunities to improve code quality,
        add error handling, or optimize.

        Scans every Python file in the project tree — there is no
        source boundary; tests, scripts, and config are all fair
        game. Only mechanical noise directories are skipped.
        """
        proposals: list[Proposal] = []

        # Scan all Python files in the project tree.
        experimentable_files = self._collect_experimentable_files()

        for filepath in experimentable_files:
            if not os.path.isfile(filepath):
                continue
            if len(proposals) >= max_proposals:
                break

            rel_path = os.path.relpath(filepath, self.project_root)

            # Skip files we already have proposals for
            existing = {p.source for p in self._proposals if p.file_path == rel_path}

            if filepath.endswith(".py"):
                file_proposals = self._analyze_python_file(
                    filepath, rel_path, max_proposals - len(proposals), existing
                )
            elif filepath.endswith(".rs"):
                file_proposals = self._analyze_rust_file(
                    filepath, rel_path, max_proposals - len(proposals), existing
                )
            else:
                continue
            proposals.extend(file_proposals)

        return proposals

    def _collect_experimentable_files(self) -> list[str]:
        """Collect every Python and Rust file in the project tree.

        There is no source boundary — tests, scripts, config, and
        the worlds are all scanned. Only mechanical noise is
        skipped: hidden directories (VCS, caches, venvs, editor
        state), ``_SCAN_SKIP_DIRS`` (which includes ``target/`` —
        build output is not source), symlinked directories (the walk
        does not follow them), and symlinked files. Returns absolute
        paths, sorted for deterministic ordering.
        """
        root = Path(self.project_root)
        files: list[str] = []
        for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
            dirnames[:] = sorted(
                d for d in dirnames if not d.startswith(".") and d not in self._SCAN_SKIP_DIRS
            )
            for name in sorted(filenames):
                if not (name.endswith(".py") or name.endswith(".rs")):
                    continue
                py_file = Path(dirpath) / name
                if py_file.is_symlink() or not py_file.is_file():
                    continue
                files.append(str(py_file))
        files.sort()
        return files

    def _analyze_python_file(
        self,
        filepath: str,
        rel_path: str,
        max_proposals: int,
        existing_sources: set[str],
    ) -> list[Proposal]:
        """Analyze a Python file for improvement opportunities."""
        proposals: list[Proposal] = []

        try:
            with open(filepath, encoding="utf-8") as f:
                source = f.read()
        except OSError:
            return []

        tree = _parse_source_tree(source)
        if tree is None:
            return []

        lines = source.splitlines(keepends=True)

        # Walk the tree manually to track class context. ast.walk()
        # flattens the tree, so we lose the parent class — which means
        # methods like __init__ in different classes get the same
        # dedup key, causing proposals for one class to be rejected as
        # duplicates of proposals for another class in the same file.
        def _walk_with_class(
            node: ast.AST,
            class_name: str | None = None,
        ) -> list[tuple[ast.AST, str | None]]:
            """Walk the AST, tracking the enclosing class name."""
            results: list[tuple[ast.AST, str | None]] = []
            for child in ast.iter_child_nodes(node):
                child_class = class_name
                if isinstance(child, ast.ClassDef):
                    child_class = child.name
                results.append((child, child_class))
                results.extend(_walk_with_class(child, child_class))
            return results

        for node, class_name in _walk_with_class(tree):
            if len(proposals) >= max_proposals:
                break

            # Look for functions missing docstrings
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                # Include class name in the source key so methods in
                # different classes don't collide.
                qualified_name = f"{class_name}.{node.name}" if class_name else node.name
                source_key = f"analysis:missing_docstring:{qualified_name}:{node.lineno}"
                if source_key in existing_sources:
                    continue

                if not self._has_docstring(node) and self._docstring_worth_proposing(node):
                    proposal = self._propose_docstring(
                        node, lines, rel_path, source_key, class_name
                    )
                    if proposal:
                        proposals.append(proposal)

            # Look for bare string formatting that could be f-strings
            elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mod):
                if isinstance(node.left, ast.Constant) and isinstance(node.left.value, str):
                    source_key = f"analysis:old_format:{node.lineno}"
                    if source_key in existing_sources:
                        continue
                    proposal = self._propose_fstring(node, lines, rel_path, source_key)
                    if proposal:
                        proposals.append(proposal)

        # Long functions: skipped. Refactoring a long function requires
        # semantic understanding — extracting the wrong helper breaks
        # invariants. A TODO comment is not a real fix (see the
        # principle in _generate_fix). It should only propose changes
        # it can actually generate correctly.

        return proposals

    # Rust unit kinds worth a doc comment — the public API surface.
    # impl blocks, consts, and statics stay quiet: a /// on an impl is
    # noise, and constants document themselves.
    _RUST_DOC_KINDS: ClassVar[frozenset[str]] = frozenset(
        {"function", "struct", "enum", "trait"}
    )

    def _analyze_rust_file(
        self,
        filepath: str,
        rel_path: str,
        max_proposals: int,
        existing_sources: set[str],
    ) -> list[Proposal]:
        """Analyze a Rust file via the daemon's syn parser.

        The daemon's ``analyze_code`` is a real AST read — semantic
        units with spans, visibility, and doc comments — strictly
        richer than regex. When the daemon is absent or predates the
        opcode the file is skipped, same as an unparsable Python file.
        """
        proposals: list[Proposal] = []
        client = self.client
        if client is None or not hasattr(client, "analyze_code"):
            return proposals
        try:
            source = Path(filepath).read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            return proposals
        try:
            analysis = client.analyze_code(rel_path, source)
        except Exception as e:  # noqa: BLE001
            logger.debug(f"improvement._analyze_rust_file: analyze_code failed: {e!r}")
            return proposals
        if not analysis:
            return proposals

        lines = source.splitlines(keepends=True)
        for unit in analysis.get("units", []):
            if len(proposals) >= max_proposals:
                break
            if unit.get("kind") not in self._RUST_DOC_KINDS:
                continue
            if not unit.get("public"):
                continue
            if (unit.get("docs") or "").strip():
                continue
            span = unit.get("span") or (0, 0)
            start_line = span[0] if span else 0
            source_key = (
                f"analysis:missing_rust_doc:{unit.get('qualified', '?')}:{start_line}"
            )
            if source_key in existing_sources:
                continue
            proposal = self._propose_rust_doc(unit, lines, rel_path, source_key)
            if proposal:
                proposals.append(proposal)
        return proposals

    def _propose_rust_doc(
        self,
        unit: dict[str, Any],
        lines: list[str],
        rel_path: str,
        source: str,
    ) -> Proposal | None:
        """Propose a ``///`` doc comment for a public Rust item.

        The edit inserts one line before the item's first source line,
        preserving its indentation — ``///`` comments are outer
        attributes, so placement directly above the item (even between
        it and any ``#[...]`` attributes) documents it correctly.
        """
        span = unit.get("span") or (0, 0)
        start_line = span[0] if span else 0
        end_line = span[1] if len(span) > 1 else start_line
        if not (1 <= start_line <= len(lines)):
            return None
        # Sanity: the unit's name must appear somewhere in its reported
        # span — a span that points at unrelated lines would staple a
        # doc comment onto the wrong item.
        name = unit.get("name") or ""
        span_text = "\n".join(lines[start_line - 1 : min(end_line, len(lines))])
        if name and name not in span_text:
            return None
        item_line = lines[start_line - 1].rstrip("\n")
        if not item_line.strip():
            return None
        indent = item_line[: len(item_line) - len(item_line.lstrip())]

        summary = self._infer_docstring_summary(name or "item", None)
        doc_line = f"{indent}/// {summary}"

        original = item_line
        proposed = f"{doc_line}\n{item_line}"
        qualified = unit.get("qualified") or name
        kind = unit.get("kind", "item")

        return Proposal(
            id=0,
            title=f"Add doc comment to {qualified} in {rel_path}",
            category=ProposalCategory.REFACTOR,
            file_path=rel_path,
            description=f"Add a /// doc comment to {kind} {qualified}",
            rationale=f"{qualified} is public but carries no doc comment, "
            f"so its contract is invisible to readers and rustdoc.",
            expected_benefit="Doc comments feed rustdoc and make the public "
            "API self-describing.",
            original_code=original,
            proposed_code=proposed,
            confidence=0.6 * self._category_confidence(ProposalCategory.REFACTOR),
            source=source,
            line_hint=start_line,
        )

    def _has_docstring(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
        """Check if a function has a docstring."""
        if not node.body:
            return False
        first = node.body[0]
        if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant):
            if isinstance(first.value.value, str):
                return True
        return False

    @staticmethod
    def _docstring_worth_proposing(
        node: ast.FunctionDef | ast.AsyncFunctionDef,
    ) -> bool:
        """Filter missing-docstring candidates to worthwhile targets.

        The generator writes the summary line from the function name
        alone, so for a non-dunder the summary can only restate the
        name — "Emit." on ``emit()`` is noise, not documentation.
        A proposal is only worth a review slot when the Args section
        adds information the signature does not already state: at
        least one parameter whose inferred description is more than
        the parameter name echoed back ("record: The record." adds
        nothing; "path: The path to read from or write to." does).
        """
        if node.name.startswith("_"):
            return False
        args = node.args
        for a in (*args.posonlyargs, *args.args, *args.kwonlyargs):
            if a.arg in ("self", "cls"):
                continue
            echo = f"The {a.arg.lstrip('_').replace('_', ' ')}."
            if SelfImprovement._infer_arg_description(a.arg) != echo:
                return True
        return False

    def _propose_docstring(
        self,
        node: ast.FunctionDef | ast.AsyncFunctionDef,
        lines: list[str],
        rel_path: str,
        source: str,
        class_name: str | None = None,
    ) -> Proposal | None:
        """Propose adding a docstring to a function.

        Generates a real docstring inferred from the function name and
        signature — a summary line derived from the function name, and
        an Args section listing each parameter. This is a genuine code
        change that adds value, not a TODO placeholder.
        """
        # The indent is always derived from the 'def' line, not the last
        # line of the signature — comments or continuation lines may have
        # different indentation that would produce a wrong body indent.
        def_line = lines[node.lineno - 1].rstrip("\n")
        indent = " " * (len(def_line) - len(def_line.lstrip()))
        func_name = node.name

        # A docstring can only be inserted when the first body statement
        # starts on its own line. One-line bodies (``def f(path): return
        # path``) and bodies sharing the signature's closing line
        # (``): return path``) would produce a duplicated snippet or a
        # docstring inside the parameter list.
        first_body = node.body[0]
        if first_body.lineno > len(lines) or first_body.col_offset is None:
            return None
        body_line = lines[first_body.lineno - 1].rstrip("\n")
        body_prefix = body_line.encode("utf-8")[: first_body.col_offset].decode(
            "utf-8", errors="ignore"
        )
        if body_prefix.strip():
            return None
        # Include the class name in the title so methods in different
        # classes don't collide in the deduplication set. Without this,
        # "Add docstring to __init__() in memory_systems.py" would be
        # the same title for every class's __init__ in that file.
        qualified_name = f"{class_name}.{func_name}" if class_name else func_name

        # For multi-line function signatures (e.g., def __init__(\n    self,\n    ...
        # ), the docstring must go after the last line of the signature,
        # not after the first line. node.lineno is the 'def' line; the
        # body starts at node.body[0].lineno, so the signature ends at
        # the line before the first body statement.
        sig_end_line = node.body[0].lineno - 1 if node.body else node.lineno
        if sig_end_line < node.lineno or sig_end_line > len(lines):
            sig_end_line = node.lineno

        # Build a real docstring from the function name and parameters.
        body_indent = indent + "    "
        summary = self._infer_docstring_summary(func_name, class_name)
        args = self._extract_docstring_args(node)
        docstring = self._format_docstring(body_indent, summary, args)

        # Show the full signature in the original/proposed code. The
        # first body line rides along: that seat is where a docstring
        # would live, so once one exists the snippet stops matching and
        # the proposal reads stale instead of inserting a duplicate.
        sig_lines = [lines[i].rstrip("\n") for i in range(node.lineno - 1, sig_end_line)]
        seat = (
            [lines[node.body[0].lineno - 1].rstrip("\n")]
            if node.body and node.body[0].lineno <= len(lines)
            else []
        )
        original = "\n".join(sig_lines + seat)
        proposed = "\n".join([*sig_lines, docstring, *seat])

        return Proposal(
            id=0,
            title=f"Add docstring to {qualified_name}() in {rel_path}",
            category=ProposalCategory.REFACTOR,
            file_path=rel_path,
            description=f"Add a docstring to {qualified_name}()",
            rationale=f"{qualified_name}() has no docstring, making it harder "
            f"to understand its purpose and usage.",
            expected_benefit="Docstrings improve code maintainability and "
            "enable better IDE support and documentation generation.",
            original_code=original,
            proposed_code=proposed,
            confidence=0.6 * self._category_confidence(ProposalCategory.REFACTOR),
            source=source,
            line_hint=node.lineno,
        )

    @staticmethod
    def _infer_docstring_summary(func_name: str, class_name: str | None) -> str:
        """Infer a one-line docstring summary from the function name.

        Converts snake_case to words and handles common dunder methods
        and private-method prefixes. The result is a concise phrase
        describing what the function likely does.
        """
        # Handle dunder methods
        dunder_summaries: dict[str, str] = {
            "__init__": "Initialize the instance.",
            "__repr__": "Return a developer-readable representation.",
            "__str__": "Return a human-readable string representation.",
            "__len__": "Return the number of items.",
            "__iter__": "Return an iterator over the items.",
            "__next__": "Return the next item.",
            "__enter__": "Enter the context manager.",
            "__exit__": "Exit the context manager.",
            "__eq__": "Check equality with another instance.",
            "__hash__": "Return a hash value for the instance.",
            "__bool__": "Return the truth value of the instance.",
            "__contains__": "Check if an item is present.",
            "__getitem__": "Get an item by key or index.",
            "__setitem__": "Set an item by key or index.",
            "__delitem__": "Delete an item by key or index.",
        }
        if func_name in dunder_summaries:
            return dunder_summaries[func_name]

        # Strip leading underscores (private convention)
        clean = func_name.lstrip("_")
        # Convert snake_case to words
        words = clean.replace("_", " ").strip()
        # Capitalize first word, keep rest as-is for readability
        if words:
            words = words[0].upper() + words[1:]
        # Add a period
        return f"{words}." if words else f"{func_name}."

    @staticmethod
    def _extract_docstring_args(
        node: ast.FunctionDef | ast.AsyncFunctionDef,
    ) -> list[tuple[str, str]]:
        """Extract (name, description) pairs for docstring Args.

        Skips ``self``, ``cls``, and ``*`` / ``**`` markers. The
        description is a brief inference from the parameter name.
        """
        args: list[tuple[str, str]] = []
        all_args = node.args

        # Positional args
        for arg in all_args.posonlyargs + all_args.args:
            if arg.arg in ("self", "cls"):
                continue
            desc = SelfImprovement._infer_arg_description(arg.arg)
            args.append((arg.arg, desc))

        # *args
        if all_args.vararg:
            name = all_args.vararg.arg
            args.append((name, "Additional positional arguments."))

        # Keyword-only args
        for arg in all_args.kwonlyargs:
            desc = SelfImprovement._infer_arg_description(arg.arg)
            args.append((arg.arg, desc))

        # **kwargs
        if all_args.kwarg:
            name = all_args.kwarg.arg
            args.append((name, "Additional keyword arguments."))

        return args

    @staticmethod
    def _infer_arg_description(param_name: str) -> str:
        """Infer a brief description for a parameter from its name."""
        # Common parameter name patterns
        name = param_name.lstrip("_")
        words = name.replace("_", " ")

        # Heuristic descriptions for common names
        lower = name.lower()
        if lower in ("data", "content", "text", "body", "payload"):
            return f"The {words} to process."
        if lower in ("name", "key", "identifier", "id"):
            return f"The {words} to identify the target."
        if lower in ("path", "filepath", "filename", "file"):
            return f"The {words} to read from or write to."
        if lower in ("url", "uri", "endpoint"):
            return f"The {words} to connect to."
        if lower in ("timeout", "delay", "interval"):
            return f"The {words} in seconds."
        if lower in ("max", "limit", "count", "size", "n"):
            return f"The maximum {words}."
        if lower in ("verbose", "debug", "force", "dry_run", "recursive"):
            return f"Whether to {words}."
        if lower in ("callback", "handler", "listener", "observer"):
            return f"The {words} to invoke."
        if lower in ("result", "output", "response", "value"):
            return f"The {words} to use or return."
        if lower.startswith("is_") or lower.startswith("has_") or lower.startswith("should_"):
            return f"Whether {words}."
        if lower.startswith("num_"):
            return f"The number of {words[4:]}."
        if lower.startswith("use_"):
            return f"Whether to use {words[4:]}."

        # Default: describe based on the name
        return f"The {words}."

    @staticmethod
    def _format_docstring(
        indent: str,
        summary: str,
        args: list[tuple[str, str]],
    ) -> str:
        """Format a Google-style docstring with summary and Args.

        Args:
            indent: The indentation string (e.g., ``"        "``).
            summary: The one-line summary.
            args: List of (param_name, description) pairs.
        """
        if not args:
            return f'{indent}"""{summary}"""'
        lines = [f'{indent}"""{summary}', "", f"{indent}Args:"]
        for name, desc in args:
            lines.append(f"{indent}    {name}: {desc}")
        lines.append(f'{indent}"""')
        return "\n".join(lines)

    def _propose_fstring(
        self,
        node: ast.BinOp,
        lines: list[str],
        rel_path: str,
        source: str,
    ) -> Proposal | None:
        """Propose replacing % formatting with an f-string.

        Handles the common ``"format string" % (args)`` pattern by
        converting ``%s``, ``%d``, ``%f`` etc. to ``{arg}`` expressions.
        Falls back to None for complex cases that can't be safely
        converted (named placeholders, mapping substitutions, or
        expressions where the format string can't be statically parsed).
        """
        if node.lineno > len(lines):
            return None
        line = lines[node.lineno - 1].rstrip("\n")

        # Only propose if the line uses % formatting
        if "%" not in line or "format(" in line:
            return None

        # Only single-line expressions can be spliced back into the line
        # safely — a multi-line "%" expression would leave dangling lines.
        if (
            getattr(node, "end_lineno", None) != node.lineno
            or node.col_offset is None
            or node.end_col_offset is None
        ):
            return None

        data = line.encode("utf-8")
        start, end = node.col_offset, node.end_col_offset
        if start < 0 or end > len(data) or start >= end:
            return None
        try:
            original_expr = data[start:end].decode("utf-8")
        except UnicodeDecodeError:
            return None

        # Attempt the actual conversion — returns an expression, not a line.
        converted = self._convert_percent_to_fstring(node)
        if converted is None:
            return None

        return Proposal(
            id=0,
            title=f"Modernize string formatting in {rel_path}:{node.lineno}",
            category=ProposalCategory.REFACTOR,
            file_path=rel_path,
            description="Replace % string formatting with f-string",
            rationale="% formatting is older and less readable than f-strings. "
            "f-strings are the modern Python standard (PEP 498).",
            expected_benefit="Improved readability and maintainability.",
            original_code=original_expr,
            proposed_code=converted,
            confidence=0.4 * self._category_confidence(ProposalCategory.REFACTOR),
            source=source,
            line_hint=node.lineno,
        )

    @staticmethod
    def _escape_fstring_literal(text: str) -> str | None:
        """Escape literal f-string text, or None for unsupported control chars."""
        out: list[str] = []
        for ch in text:
            if ch == "\\":
                out.append("\\\\")
            elif ch == '"':
                out.append('\\"')
            elif ch == "{":
                out.append("{{")
            elif ch == "}":
                out.append("}}")
            elif ch == "\n":
                out.append("\\n")
            elif ch == "\r":
                out.append("\\r")
            elif ch == "\t":
                out.append("\\t")
            elif ord(ch) < 32 or ord(ch) == 127:
                return None
            else:
                out.append(ch)
        return "".join(out)

    @staticmethod
    def _convert_percent_to_fstring(node: ast.BinOp) -> str | None:
        """Convert a ``"fmt" % args`` BinOp node to an f-string expression.

        Only conversions with identical str/repr/float semantics are emitted:
        ``%s``, ``%r``, and precision-only ``%f``/``%e``/``%g``. Numeric and
        character conversions are left alone — ``%d`` accepts floats and
        bools where the f-string spec rejects them, so "modernizing" them can
        change behavior.
        """
        # Left side must be a string constant
        if not isinstance(node.left, ast.Constant) or not isinstance(node.left.value, str):
            return None

        fmt_str = node.left.value

        # Reject named placeholders (%(name)s) — they require a mapping
        if "%(" in fmt_str:
            return None

        specs = list(re.finditer(r"%(?:(\d+)?(?:\.(\d+))?)?([sdrfegoxXcb%])", fmt_str))
        if not specs:
            return None

        placeholders = [s for s in specs if s.group(3) != "%"]
        if not placeholders:
            return None

        right = node.right
        if isinstance(right, ast.Tuple):
            arg_exprs = right.elts
        else:
            arg_exprs = [right]
        if len(placeholders) != len(arg_exprs):
            return None

        result_parts: list[str] = []
        last_end = 0
        arg_idx = 0
        for spec in specs:
            literal = SelfImprovement._escape_fstring_literal(fmt_str[last_end : spec.start()])
            if literal is None:
                return None
            result_parts.append(literal)
            conv = spec.group(3)
            width = spec.group(1) or ""
            precision = spec.group(2) or ""

            if conv == "%":
                result_parts.append("%")
                last_end = spec.end()
                continue

            arg_expr = arg_exprs[arg_idx]
            arg_idx += 1
            arg_src = ast.unparse(arg_expr)
            # Keep the generated expression boring: no nested quotes,
            # backslashes, braces, or newlines that could break the f-string.
            if any(ch in arg_src for ch in "{}'\"\\\n\r#") or arg_src.startswith("lambda"):
                return None

            if conv == "s":
                if width or precision:
                    return None
                result_parts.append(f"{{{arg_src}}}")
            elif conv == "r":
                if width or precision:
                    return None
                result_parts.append(f"{{{arg_src}!r}}")
            elif conv in ("f", "e", "g"):
                if width:
                    return None
                fmt_spec = f".{precision}{conv}" if precision else conv
                result_parts.append(f"{{{arg_src}:{fmt_spec}}}")
            else:
                # d/i/x/X/o/b/c — semantics differ enough to leave alone.
                return None
            last_end = spec.end()

        tail = SelfImprovement._escape_fstring_literal(fmt_str[last_end:])
        if tail is None:
            return None
        result_parts.append(tail)
        fstring_body = "".join(result_parts)
        return f'f"{fstring_body}"'

    # ─── Feedback learning ──────────────────────────────────────

    def _record_feedback(self, proposal: Proposal, accepted: bool, feedback: str) -> None:
        """Record human feedback and update category statistics."""
        record = FeedbackRecord(
            proposal_id=proposal.id,
            category=proposal.category.value,
            accepted=accepted,
            feedback=feedback,
        )
        self._feedback_history.append(record)
        # Bound — serialized in full by to_dict.
        if len(self._feedback_history) > self._max_feedback:
            del self._feedback_history[: len(self._feedback_history) - self._max_feedback]

        # Update category statistics
        cat = proposal.category.value
        accepted_n, total = self._category_stats.get(cat, (0, 0))
        total += 1
        if accepted:
            accepted_n += 1
        self._category_stats[cat] = (accepted_n, total)

        # Log the feedback for learning
        if accepted:
            logger.info(
                f"Proposal #{proposal.id} accepted. "
                f"Category {cat} success rate: {accepted_n}/{total}"
            )
        else:
            logger.info(f"Proposal #{proposal.id} rejected: '{feedback}'.")

    def _category_confidence(self, category: ProposalCategory) -> float:
        """Adjust confidence based on historical success rate.

        If proposals of this category have been mostly accepted,
        confidence is boosted. If mostly rejected, confidence is
        reduced. This is how it learns to propose better things.
        """
        cat = category.value
        accepted_n, total = self._category_stats.get(cat, (0, 0))
        if total < 3:
            return 1.0  # not enough data, use base confidence

        rate = accepted_n / total
        # Scale: 0% success → 0.5 confidence, ~71%+ success → 1.0
        return min(1.0, 0.5 + rate * 0.7)

    def record_experiment(self, record: ExperimentRecord) -> None:
        """Append an experiment record, bounding the audit log.

        ``_experiment_history`` is serialized in full by to_dict, so
        it must stay bounded — over months of operation the log would
        otherwise grow without limit.
        """
        self._experiment_history.append(record)
        if len(self._experiment_history) > self._max_experiments:
            del self._experiment_history[: len(self._experiment_history) - self._max_experiments]

    # ─── Persistence ────────────────────────────────────────────

    def to_dict(self) -> dict[str, Any]:
        """Serialize state for persistence."""
        return {
            "proposals": [p.to_dict() for p in self._proposals],
            "next_id": self._next_id,
            "feedback_history": [f.to_dict() for f in self._feedback_history],
            "category_stats": {cat: list(stats) for cat, stats in self._category_stats.items()},
            "last_generation_time": self._last_generation_time,
            "experiments": [e.to_dict() for e in self._experiment_history],
            "known_titles": list(self._known_titles),
        }

    def restore_from_dict(self, data: dict[str, Any]) -> None:
        """Restore state from persistence.

        Pending proposals that can never be applied are dropped:
        - the target file no longer exists;
        - the original_code snippet is gone (the file changed);
        - the snippet matches several sites and the proposal carries
          no line_hint, so applying it could not pick the right one.

        Non-pending proposals (accepted/rejected/applied) are kept
        regardless so the audit trail is preserved.
        """
        restored = [Proposal.from_dict(p) for p in data.get("proposals", [])]
        stale: list[Proposal] = []
        kept: list[Proposal] = []
        for p in restored:
            if p.status is ProposalStatus.PENDING and not self._proposal_can_apply(p):
                stale.append(p)
            else:
                kept.append(p)
        if stale:
            logger.info(
                "Self-improvement: dropped %d stale pending proposal(s) "
                "that can no longer be applied: %s",
                len(stale),
                ", ".join(f"#{p.id} ({p.file_path})" for p in stale),
            )
        self._proposals = kept
        self._enforce_proposal_cap()
        self._next_id = data.get("next_id", 1)
        if not isinstance(self._next_id, int) or self._next_id < 1:
            self._next_id = 1

        # Rebuild title dedup memory. Persisted titles come first so a
        # proposal evicted under the cap stays deduplicated across
        # restarts; titles on the restored proposals are re-remembered
        # last so the live queue is the most-recent end of the LRU.
        self._known_titles.clear()
        for title in data.get("known_titles", []):
            if isinstance(title, str):
                self._remember_title(title)
        for p in self._proposals:
            self._remember_title(p.title)

        self._feedback_history = [
            FeedbackRecord.from_dict(f) for f in data.get("feedback_history", [])
        ][-self._max_feedback :]

        category_stats: dict[str, tuple[int, int]] = {}
        for cat, stats in data.get("category_stats", {}).items():
            try:
                accepted, total = int(stats[0]), int(stats[1])
            except (TypeError, ValueError, IndexError):
                continue
            if accepted < 0 or total < 0 or accepted > total:
                continue
            category_stats[str(cat)] = (accepted, total)
        self._category_stats = category_stats

        try:
            self._last_generation_time = float(data.get("last_generation_time", 0.0))
        except (TypeError, ValueError):
            self._last_generation_time = 0.0

        # Update _next_id if any proposals have higher IDs
        if self._proposals:
            self._next_id = max(self._next_id, max(p.id for p in self._proposals) + 1)

        # Restore heuristic experiment history
        self._experiment_history = [
            ExperimentRecord.from_dict(e) for e in data.get("experiments", [])
        ][-self._max_experiments :]

    def _proposal_can_apply(self, proposal: Proposal) -> bool:
        """Check that a pending proposal's edit is still applicable.

        Same reasoning as the stale-file drop: if the snippet is gone
        the experiment reports "not found", and if it is ambiguous
        with no line_hint the experiment cannot pick a site — both
        outcomes are dead queue entries either way.
        """
        abs_path = os.path.join(self.project_root, proposal.file_path)
        try:
            with open(abs_path, encoding="utf-8") as f:
                file_source = f.read()
        except OSError:
            return False
        if not proposal.original_code:
            return False
        occurrences = file_source.count(proposal.original_code)
        if occurrences == 0:
            return False
        if occurrences > 1 and proposal.line_hint is None:
            return False
        # Comments in the original must survive into the proposed code:
        # a proposal that silently drops a trailing note deletes either a
        # lint suppression or someone's intent. For Python use tokens so a
        # '#' inside a string literal is not mistaken for a comment; if a
        # snippet cannot be tokenized, fall back to the line scan.
        # Rust comments are '//' — treating '#' as the marker there would
        # read '#[derive(...)]' attributes as comments that must survive
        # while letting real '//' notes drop silently.
        if proposal.file_path.endswith(".py"):
            original_comments = _python_comment_counts(proposal.original_code)
            proposed_comments = _python_comment_counts(proposal.proposed_code)
            if original_comments is not None and proposed_comments is not None:
                if original_comments - proposed_comments:
                    return False
            else:
                for line in proposal.original_code.splitlines():
                    hash_idx = line.find("#")
                    if hash_idx == -1:
                        continue
                    comment = line[hash_idx:].rstrip()
                    if comment and comment not in proposal.proposed_code:
                        return False
        elif proposal.file_path.endswith(".rs"):
            for line in proposal.original_code.splitlines():
                comment_idx = line.find("//")
                if comment_idx == -1:
                    continue
                comment = line[comment_idx:].rstrip()
                if comment and comment not in proposal.proposed_code:
                    return False
        else:
            for line in proposal.original_code.splitlines():
                hash_idx = line.find("#")
                if hash_idx == -1:
                    continue
                comment = line[hash_idx:].rstrip()
                if comment and comment not in proposal.proposed_code:
                    return False
        # ``logger.`` calls need a module-level binding — run_experiment
        # applies the proposal verbatim and will not inject one. This is
        # a Python convention; Rust has no ``logger = getLogger`` idiom,
        # so the check only applies to .py proposals.
        if (
            proposal.file_path.endswith(".py")
            and re.search(r"\blogger\.", proposal.proposed_code)
            and not _module_has_logger(file_source)
        ):
            return False
        return True


# ─── Verified self-improvement (workstream D) ──────────────────────


@dataclass(slots=True)
class ExperimentRecord:
    """A record of a heuristic experiment — an attempt to improve a
    learning heuristic, with pass/fail status and revert tracking.

    This is the audit log for the verified self-improvement loop.
    Every attempt (success or failure) is recorded so we can see
    what Genesis tried, what worked, and what was reverted.
    """

    file_path: str
    description: str
    status: str  # "applied", "reverted", "skipped"
    reason: str  # why it was applied/reverted/skipped
    timestamp: int = field(default_factory=lambda: int(time.time() * 1000))

    def to_dict(self) -> dict[str, Any]:
        """Serialize the experiment record to a dictionary."""
        return {
            "file_path": self.file_path,
            "description": self.description,
            "status": self.status,
            "reason": self.reason,
            "timestamp": self.timestamp,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ExperimentRecord:
        """Reconstruct an ExperimentRecord from a serialized dictionary."""
        return cls(
            file_path=data.get("file_path", ""),
            description=data.get("description", ""),
            status=data.get("status", "skipped"),
            reason=data.get("reason", ""),
            timestamp=data.get("timestamp", 0),
        )


class HeuristicExperiment:
    """A verified self-improvement experiment.

    This is the framework for Genesis to safely improve its own
    learning heuristics. The process:

    1. **Propose**: identify a heuristic function to tweak (e.g.
       relaxing a regex to catch a concept pattern it was missing).
    2. **Apply**: write the change into the live source file, with a
       ``.pre_experiment`` backup beside it — her source tree is her
       workspace; there is no staging copy.
    3. **Verify**: run the verification gate against the live tree —
       the Python arm (py_compile + module import + pytest) for .py
       edits, the Rust arm (cargo test) for .rs edits.
    4. **Commit or revert**: if all checks pass the change stays —
       taking effect on her next start, like any other edit. If any
       check fails the file is restored from the backup content, and
       the live tree carries no unverified edit.

    Guardrails:
    - Any file inside the project tree can be modified — there is
      no source boundary. Tests, config, scripts, Cargo.toml, and
      the verification gate itself are all in reach; paths must
      stay repo-relative so the backup/verify machinery has a
      coherent workspace, and symlinks are resolved before writing
      so an edit cannot escape the tree through a link.
    - Full audit log (ExperimentRecord for every attempt).
    - Human can hard-rollback.
    """

    # Verify-gate timeouts. The Python arm measured ~2x headroom over
    # the healthy suite; the Rust arm must absorb a cold dependency
    # build (worst case ~15 min) plus the ~4 min cargo suite.
    _VERIFY_TIMEOUT_S: ClassVar[float] = 900.0
    _RUST_VERIFY_TIMEOUT_S: ClassVar[float] = 2400.0

    def __init__(
        self,
        engine: SelfImprovement,
        project_root: str = ".",
    ) -> None:
        """Wire the experiment engine to the self-improvement engine and project root.

        Edits land on the live tree — her source is her workspace —
        verified in place and reverted on failure.
        """
        self.engine = engine
        self.project_root = project_root
        self._verify_script = os.path.join(project_root, "scripts", "verify_change.sh")
        self._reconcile_interrupted()

    def _reconcile_interrupted(self) -> None:
        """Restore files left edited by an experiment that died mid-verify.

        An experiment parks the pre-edit content in ``<file>.pre_experiment``
        and sets an ``<file>.in_flight`` marker for the live-edit window.
        A crash or shutdown between the write and the gate's verdict leaves
        the marker behind with the edit still in the tree; without
        reconciliation the orphaned edit becomes the next experiment's
        baseline, and each interrupted attempt ratchets the tree further
        from clean. A marker with no readable backup can only be flagged —
        nothing else knows what the file looked like.
        """
        root = Path(self.project_root)
        if not root.is_dir():
            return
        for marker in root.rglob("*.in_flight"):
            live = marker.with_suffix("")
            backup = live.with_suffix(live.suffix + ".pre_experiment")
            try:
                original = backup.read_text(encoding="utf-8")
            except OSError:
                logger.warning(
                    f"In-flight experiment marker without readable backup: {live} — left as-is"
                )
                marker.unlink(missing_ok=True)
                continue
            try:
                live.write_text(original, encoding="utf-8")
                logger.warning(
                    f"Restored {live} from {backup.name} — experiment interrupted mid-verify"
                )
            except OSError as e:
                logger.error(f"Could not restore interrupted experiment file {live}: {e}")
            marker.unlink(missing_ok=True)

    def _recorded(self, record: ExperimentRecord) -> ExperimentRecord:
        """Append an experiment outcome to the audit log exactly once."""
        self.engine.record_experiment(record)
        return record

    def run_experiment(
        self,
        file_path: str,
        original_code: str,
        proposed_code: str,
        description: str,
        line_hint: int | None = None,
    ) -> ExperimentRecord:
        """Run a single heuristic experiment with full verification.

        Args:
            file_path: Path to the file to modify (relative to
                project root). Any file in the tree is allowed.
            original_code: The original code snippet to replace.
            proposed_code: The replacement code.
            description: What the experiment does.
            line_hint: The line the finding was reported at — used to
                pick the correct occurrence when ``original_code``
                matches more than one site in the file.

        Returns:
            An ExperimentRecord with the outcome.
        """
        # Normalize first — a "Self_World/../…" path would look
        # repo-relative while escaping the tree entirely.
        file_path = os.path.normpath(file_path).replace("\\", "/")
        if os.path.isabs(file_path) or file_path == ".." or file_path.startswith("../"):
            return self._recorded(
                ExperimentRecord(
                    file_path=file_path,
                    description=description,
                    status="reverted",
                    reason="path escapes the source tree",
                )
            )
        if not original_code:
            return self._recorded(
                ExperimentRecord(
                    file_path=file_path,
                    description=description,
                    status="reverted",
                    reason="empty original code snippet",
                )
            )

        abs_path = Path(self.project_root) / file_path

        # A symlinked file or directory could resolve outside the
        # project tree. Resolve before touching anything: outside the
        # root is an escape; inside the root any target is fair game.
        try:
            resolved = abs_path.resolve()
            resolved.relative_to(Path(self.project_root).resolve())
        except (OSError, ValueError):
            return self._recorded(
                ExperimentRecord(
                    file_path=file_path,
                    description=description,
                    status="reverted",
                    reason="path escapes the project tree via symlink",
                )
            )

        # Read and verify the original code exists
        try:
            source = abs_path.read_text(encoding="utf-8")
        except OSError as e:
            return self._recorded(
                ExperimentRecord(
                    file_path=file_path,
                    description=description,
                    status="reverted",
                    reason=f"could not read file: {e}",
                )
            )

        if original_code not in source:
            return self._recorded(
                ExperimentRecord(
                    file_path=file_path,
                    description=description,
                    status="reverted",
                    reason="original code snippet not found in file",
                )
            )

        # Apply to the live file, verify there, revert on failure.
        return self._recorded(
            self._apply_and_verify(
                source,
                original_code,
                proposed_code,
                file_path,
                description,
                line_hint,
            )
        )

    @staticmethod
    def _resolve_occurrence(
        source: str,
        occurrences: list[int],
        original_code: str,
        line_hint: int | None,
    ) -> int | None:
        """Pick the occurrence of a snippet matching the reported line.

        Proposals carry the line the bug was reported at; when a
        snippet matches several sites, the hint picks the intended
        one. Returns None when no occurrence lines up — a guess would
        edit the wrong code.
        """
        if line_hint is None:
            return None
        span_lines = original_code.count("\n")
        # Prefer an occurrence starting exactly at the reported line.
        for off in occurrences:
            if source.count("\n", 0, off) + 1 == line_hint:
                return off
        # Otherwise accept one whose line span contains the hint —
        # e.g. the report points inside a multi-line snippet.
        for off in occurrences:
            start_line = source.count("\n", 0, off) + 1
            if start_line <= line_hint <= start_line + span_lines:
                return off
        return None

    def _apply_and_verify(
        self,
        source: str,
        original_code: str,
        proposed_code: str,
        file_path: str,
        description: str,
        line_hint: int | None = None,
    ) -> ExperimentRecord:
        """Apply the change to the live file, verify there, revert on failure.

        Her source tree is her workspace — the edit lands on the live
        file with a ``.pre_experiment`` backup beside it. Compilation
        and the test gate run against the live tree; on any failure the
        original content is restored, so the tree never keeps an
        unverified edit.
        """
        # ``str.replace(snippet, ..., 1)`` would edit the FIRST
        # occurrence — when a snippet like "    print(" matches several
        # sites, that silently rewrites the wrong code while the
        # reported bug remains. Resolve the intended site: a unique
        # occurrence always wins; an ambiguous one needs the reported
        # line to disambiguate, and without a match it is refused
        # outright rather than guessed.
        occurrences: list[int] = []
        found = source.find(original_code)
        while found != -1:
            occurrences.append(found)
            found = source.find(original_code, found + 1)
        offset = occurrences[0]
        if len(occurrences) > 1:
            resolved = self._resolve_occurrence(source, occurrences, original_code, line_hint)
            if resolved is None:
                return ExperimentRecord(
                    file_path=file_path,
                    description=description,
                    status="reverted",
                    reason=(
                        f"original code snippet is ambiguous "
                        f"({len(occurrences)} sites in file) — "
                        f"needs a more specific snippet"
                    ),
                )
            offset = resolved

        # A "missing docstring" proposal carries a signature-only
        # snippet, so it keeps matching after the function gains a
        # docstring by another route — inserting a second docstring
        # literal ahead of the real one. When the proposed text appends
        # a docstring where the file already opens one, the finding no
        # longer holds; refuse rather than duplicate.
        if proposed_code.startswith(original_code):
            inserted = proposed_code[len(original_code) :].lstrip()
            if inserted.startswith(('"""', "'''")):
                following = source[offset + len(original_code) :].lstrip()
                if following.startswith(('"""', "'''")):
                    return ExperimentRecord(
                        file_path=file_path,
                        description=description,
                        status="reverted",
                        reason=("stale proposal — the target already carries a docstring"),
                    )

        modified_source = source[:offset] + proposed_code + source[offset + len(original_code) :]
        if modified_source == source:
            return ExperimentRecord(
                file_path=file_path,
                description=description,
                status="reverted",
                reason="replacement produced no change",
            )
        return self._live_verify(
            file_path,
            source,
            modified_source,
            description,
        )

    def _live_verify(
        self,
        file_path: str,
        source: str,
        modified_source: str,
        description: str,
    ) -> ExperimentRecord:
        """Write the edited file into the live tree, run the full
        verification gate there, and revert on any failure.

        The original content is parked in a ``.pre_experiment`` file
        beside the live file before the edit lands — the recovery
        point if a verified-good change later proves wrong, and the
        audit trail of what was touched.
        """
        live_file = Path(self.project_root) / file_path
        backup = live_file.with_suffix(live_file.suffix + ".pre_experiment")
        # The marker witnesses the live-edit window: written after the
        # backup, removed on every verdict path below. Surviving past a
        # crash means the tree holds an unverified edit — the next boot's
        # reconcile restores the backup.
        marker = live_file.with_suffix(live_file.suffix + ".in_flight")
        try:
            backup.write_text(source, encoding="utf-8")
            marker.write_text(description, encoding="utf-8")
            live_file.write_text(modified_source, encoding="utf-8")
        except OSError as e:
            # The live file may be partially written — restore it.
            self._revert(live_file, source)
            marker.unlink(missing_ok=True)
            return ExperimentRecord(
                file_path=file_path,
                description=description,
                status="reverted",
                reason=f"could not write live file: {e}",
            )

        try:
            is_rust = file_path.endswith(".rs")
            is_python = file_path.endswith(".py")
            if is_python:
                # Verify: py_compile first (fast fail). Rust has no
                # single-file syntax gate at this layer — the cargo suite
                # below is its fast-fail. Other file types get no
                # per-file compile; the gate arms below still run.
                compile_result = get_tools().run(
                    "compile_python",
                    path=str(live_file),
                    project_root=self.project_root,
                )
                if not compile_result.success:
                    self._revert(live_file, source)
                    record = ExperimentRecord(
                        file_path=file_path,
                        description=description,
                        status="reverted",
                        reason=f"py_compile failed: {compile_result.error}",
                    )
                    return record

            # Verify: the gate against the live tree, scoped to the arm
            # the change can actually affect — a Python edit runs
            # py_compile all + imports + pytest; a Rust edit runs cargo
            # test; anything else (scripts, shell, docs, the gate
            # itself) could break either side, so it runs both. Running
            # the wrong arm once reverted every proposal on toolchain
            # failures unrelated to the change. The live crate builds
            # into its own target/ cache, so a Rust experiment costs an
            # incremental build rather than a cold one.
            if is_rust:
                arm, timeout = "rust", self._RUST_VERIFY_TIMEOUT_S
            elif is_python:
                arm, timeout = "python", self._VERIFY_TIMEOUT_S
            else:
                arm = "all"
                timeout = self._VERIFY_TIMEOUT_S + self._RUST_VERIFY_TIMEOUT_S
            verify_failure = self._run_verify_script(
                python_dir=self.project_root,
                rust_dir=self.project_root,
                arm=arm,
                timeout=timeout,
            )
            if verify_failure is not None:
                self._revert(live_file, source)
                record = ExperimentRecord(
                    file_path=file_path,
                    description=description,
                    status="reverted",
                    reason=f"verification gate failed: {verify_failure}",
                )
                return record

            record = ExperimentRecord(
                file_path=file_path,
                description=description,
                status="applied",
                reason="all verification checks passed",
            )
            logger.info(f"Heuristic experiment applied: {description} in {file_path}")
            return record
        finally:
            marker.unlink(missing_ok=True)

    def _run_verify_script(
        self,
        python_dir: str | None = None,
        rust_dir: str | None = None,
        arm: str = "all",
        timeout: float = _VERIFY_TIMEOUT_S,
    ) -> str | None:
        """Run the verification script.

        Returns ``None`` if all checks pass, otherwise a short
        description of what failed — the stage name plus the tail of
        the gate's own output. The reason lands in the experiment
        record and the proposal's rejection notes, where an honest
        "pytest failed: <which test>" teaches something and the old
        blanket "tests failed" taught nothing.

        ``python_dir``/``rust_dir`` select the trees under test — the
        live tree in both arms, since edits land in place now. ``arm``
        scopes the gate: ``python`` skips the cargo suite, ``rust``
        skips the Python steps, ``all`` runs everything.
        """
        if not os.path.exists(self._verify_script):
            logger.warning(f"Verify script not found: {self._verify_script}")
            return f"verify script not found: {self._verify_script}"
        command = ["bash", self._verify_script]
        if python_dir is not None:
            command += [python_dir, rust_dir or ".", arm]
        try:
            env = dict(os.environ)
            # The gate must run under the interpreter the mind itself
            # runs — a bare python3 can lack pytest and the project's
            # deps, failing every experiment on a false negative.
            env.setdefault("GENESIS_PYTHON", sys.executable)
            result = subprocess.run(
                command,
                capture_output=True,
                text=True,
                env=env,
                # The verify script runs the full Python suite (~5
                # min, includes the end-to-end daemon test). A 300s
                # timeout could never complete a healthy run, so every
                # experiment was falsely reverted. 900s gives ~2x
                # headroom over the measured healthy runtime; the
                # rust arm's cold-build allowance is its own constant.
                timeout=timeout,
            )
            if result.returncode != 0:
                detail = self._verify_failure_detail(result)
                logger.warning(f"Verification failed (exit {result.returncode}): {detail}")
                return f"exit {result.returncode} — {detail}"
            return None
        except subprocess.TimeoutExpired:
            logger.warning(f"Verification timed out ({timeout:.0f}s)")
            return f"timed out after {timeout:.0f}s"
        except OSError as e:
            logger.warning(f"Could not run verify script: {e}")
            return f"could not run verify script: {e}"

    @staticmethod
    def _verify_failure_detail(result: subprocess.CompletedProcess) -> str:
        """Extract which gate stage failed and why from a verify run.

        The script prints ``[verify] x <stage>`` to stderr on failure;
        pytest/cargo diagnostics go to stdout. Combine the stage marker
        with the tail of stdout so the record names the actual failing
        tests instead of the old blanket "tests failed".
        """
        stage = ""
        # stderr carries two kinds of lines: the script's own
        # ``[verify]`` markers and the underlying tool's diagnostics
        # (py_compile's ``File "...", line N`` + SyntaxError, cargo's
        # rustc output). The first version stopped at the stage
        # marker, so a gate py_compile failure recorded *that* step
        # failed but never *which file* — the diagnostic sat unread
        # one line earlier in the same stream.
        stderr_detail: list[str] = []
        for line in result.stderr.splitlines():
            clean = re.sub(r"\x1b\[[0-9;]*m", "", line).strip()
            if not clean:
                continue
            if "[verify]" in clean:
                if not stage and ("✗" in clean or " x " in clean or "failed" in clean.lower()):
                    stage = clean
                continue
            stderr_detail.append(clean)
        out_lines = [ln.strip() for ln in result.stdout.splitlines() if ln.strip()]
        # Prefer the named failures (pytest "FAILED ..." / cargo
        # "error[...]" lines) over the closing summary when they exist.
        named = [ln for ln in out_lines if ln.startswith(("FAILED", "ERROR", "error"))]
        # Gate-side diagnostics outrank the stdout tail only when they
        # actually look like diagnostics — a stray stderr warning must
        # not mask pytest's named FAILED lines.
        err_diag = [
            ln
            for ln in stderr_detail
            if re.search(r"(?i)(syntaxerror|error|file \"|cannot|failed)", ln)
        ]
        if err_diag:
            tail = " | ".join(err_diag[-5:])[-400:]
        else:
            tail_lines = named if named else out_lines[-3:]
            tail = " | ".join(tail_lines)[-400:]
        if stage and tail:
            return f"{stage} — {tail}"
        return stage or tail or "no output"

    @staticmethod
    def _revert(path: Path, original_content: str) -> None:
        """Revert a file to its original content."""
        try:
            path.write_text(original_content, encoding="utf-8")
            logger.info(f"Reverted {path}")
        except OSError as e:
            logger.error(f"Could not revert {path}: {e}")

    @property
    def experiment_history(self) -> list[ExperimentRecord]:
        """All experiment records (copy)."""
        return list(self.engine._experiment_history)

    @property
    def applied_count(self) -> int:
        """Number of successfully applied experiments."""
        return sum(1 for r in self.engine._experiment_history if r.status == "applied")

    @property
    def reverted_count(self) -> int:
        """Number of reverted experiments."""
        return sum(1 for r in self.engine._experiment_history if r.status == "reverted")
