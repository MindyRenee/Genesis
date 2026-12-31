"""Mind projects — biological project creation, management, and notes.

Project creation is a frontal creative act, not a wrapper around the
workstation. Her chemistry and brain rhythm reach the creator as raw
channels: valence and arousal written by the neurochemistry, the
measured chemical levels themselves, and each live band power. The
channels sum to one pressure and warp the project's shape dials — how
much of what she knows the project embeds, and how densely it links
it — through the same ``uniform ^ exp(-tanh P)`` law her drawing hand
uses (``parietal_lobe.hand``). No channel is weighted or named, and
silent channels leave the dials at rest. The workstation only carries
out the result on disk.
"""

from __future__ import annotations

import logging
import math
import random
from typing import TYPE_CHECKING, Any

from Outer_World.Python.workstation.project_creator import archive_project as _archive_project
from Outer_World.Python.workstation.project_creator import (
    clear_project_notes,
    create_project,
    leave_project_note,
    list_projects,
    manage_project_lifecycle,
    projects_with_notes,
    read_project_notes,
)
from Outer_World.Python.workstation.project_creator import restore_project as _restore_project
from Self_World.Python.genesis_client.protocol import CHEM_NAMES, EMOTIONAL_TAG_SIZE
from Self_World.Python.parietal_lobe import hand

logger = logging.getLogger(__name__)

# Project shape dials. The low end keeps a project a real queryable
# structure; the high end is the composer's full gather limit.
_PROJECT_MIN_ENTRIES = 4
_PROJECT_MAX_ENTRIES = 40
_PROJECT_MIN_RELATIONS = 4
_PROJECT_MAX_RELATIONS = 40


def _finite_or(value: Any, default: float) -> float:
    """Return finite floats; malformed or non-finite values use ``default``."""
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError):
        return default
    return result if math.isfinite(result) else default


class ProjectsMixin:  # noqa: V102 — wired via mind.py (Mind inherits ProjectsMixin)
    """Mixin for :class:`Mind` — see module docstring."""

    if TYPE_CHECKING:
        # Attributes and cross-mixin methods are provided by the
        # composed class (see mind.py).
        def __getattr__(self, name: str) -> Any: ...

    def _project_channels(self) -> list[float]:
        """Live chemical and wave readings, untouched, for the shape dials.

        The felt channels (valence, arousal) are what the chemicals
        wrote into emotion; the measured neurochemical levels and each
        band power arrive as themselves. Nothing interprets them —
        the pressure is their exact sum, the same way currents sum on
        the same axon. An unreadable body contributes no channel.
        """
        channels: list[float] = []
        try:
            emotion = self.feel()
            channels.extend(
                [
                    _finite_or(getattr(emotion, "valence", 0.0), 0.0),
                    _finite_or(getattr(emotion, "arousal", 0.5), 0.5),
                ]
            )
        except Exception as e:  # noqa: BLE001
            logger.debug(f"frontal_lobe.projects._project_channels: {e!r}")
        try:
            chemicals = self.client.get_state().chemicals
            channels.extend(_finite_or(level, 0.0) for level in chemicals.values())
        except Exception as e:  # noqa: BLE001
            logger.debug(f"frontal_lobe.projects._project_channels: {e!r}")
        try:
            powers = getattr(self.brain_waves(), "powers", None)
            if powers:
                channels.extend(_finite_or(value, 0.0) for value in powers.values())
        except Exception as e:  # noqa: BLE001
            logger.debug(f"frontal_lobe.projects._project_channels: {e!r}")
        return channels

    def create_project(self, description: str, *, channels: list[float] | None = None):
        """Create a Python project from a description, shaped by her state.

        Composes a real, queryable knowledge-base module from its
        concept network — not a ``print()`` scaffold. The project's
        breadth dials are sampled uniformly and warped by her live
        channels (``_project_channels``): valence, arousal, the
        neurochemical levels, and every brain-wave band power. The
        pressure chooses how many knowledge entries and typed
        relations the project carries; the frontal creative act
        decides the shape, the workstation writes and verifies it.

        Args:
            description: A natural-language description / topic.
            channels: Optional channel readings for tests or offline
                runs; when omitted the live chemical/wave channels are
                read from her body.

        Returns:
            A ProjectResult describing what was created.
        """
        live = self._project_channels() if channels is None else list(channels)
        rng = random.Random()
        max_entries = _PROJECT_MIN_ENTRIES + int(
            hand.dial(rng.random(), live) * (_PROJECT_MAX_ENTRIES - _PROJECT_MIN_ENTRIES + 1)
        )
        max_relations = _PROJECT_MIN_RELATIONS + int(
            hand.dial(rng.random(), live) * (_PROJECT_MAX_RELATIONS - _PROJECT_MIN_RELATIONS + 1)
        )
        return create_project(
            description=description,
            data_dir=self.data_dir,
            network=self.brain.frontal.network,
            max_entries=max_entries,
            max_relations=max_relations,
            should_stop=getattr(self, "_shutdown_requested", None),
        )

    def list_projects(self) -> list[dict]:
        """List all projects Genesis has created.

        Returns a list of dicts with name, path, file count, size in
        bytes, and status ("active" or "archived") for each project.
        Active projects are expanded directories; archived projects
        are compressed ``.tar.zst`` files.
        """
        return list_projects(self.data_dir)

    def archive_project(self, name: str) -> bool:
        """Archive a project to ``.tar.zst`` and reclaim its space.

        It has full autonomy over its project lifecycle. This
        compresses the project into the archive directory and removes
        the expanded files.
        """
        return _archive_project(
            name, self.data_dir, should_stop=getattr(self, "_shutdown_requested", None)
        )

    def restore_project(self, name: str) -> bool:
        """Restore an archived project from its ``.tar.zst`` archive."""
        return _restore_project(
            name, self.data_dir, should_stop=getattr(self, "_shutdown_requested", None)
        )

    def manage_projects(self) -> list[str]:  # noqa: V105 — wired via genesis_cli.py
        """Autonomously manage project storage to stay within bounds.

        It reviews its own projects and archives ones that are too
        large or too numerous. Returns the list of project names it
        archived.
        """
        return manage_project_lifecycle(
            self.data_dir, should_stop=getattr(self, "_shutdown_requested", None)
        )

    def _projects_status_summary(self) -> dict[str, Any]:
        """Return a compact summary of its project portfolio for status().

        Exposes counts (active, archived, total) and total size so its
        creative output is visible through introspection without
        requiring a full ``list_projects()`` call.
        """
        try:
            projects = list_projects(self.data_dir)
        except Exception as e:  # noqa: BLE001
            logger.debug(f"mind.projects._projects_status_summary: {e!r}")
            return {"active": 0, "archived": 0, "total": 0, "total_size_bytes": 0}
        active = sum(1 for p in projects if p.get("status") == "active")
        archived = sum(1 for p in projects if p.get("status") == "archived")
        total_size = sum(p.get("size_bytes", 0) for p in projects)
        return {
            "active": active,
            "archived": archived,
            "total": len(projects),
            "total_size_bytes": total_size,
        }

    def note_project(self, project_name: str, note: str) -> bool:  # noqa: V105 — wired via genesis_cli.py
        """Leave a mentor's note on one of Genesis's projects.

        The note is appended to ``NOTES.md`` in the project directory.
        Genesis absorbs notes via ``absorb_project_notes()`` — it
        reads them, stores them as long-term memory, and adds what it
        learned to its concept network.

        Args:
            project_name: The project to leave a note on.
            note: The feedback/explanation text.

        Returns:
            True if the note was written, False if the project doesn't exist.
        """
        return leave_project_note(self.data_dir, project_name, note)

    def read_project_notes(self, project_name: str) -> str | None:
        """Read the notes left on a project.

        Returns the raw notes text, or None if there are no notes.
        """
        return read_project_notes(self.data_dir, project_name)

    def absorb_project_notes(self, project_name: str | None = None) -> str:  # noqa: V105 — wired via genesis_cli.py + Outer_World/workstation/project_creator.py
        """Read and absorb mentor notes from project(s).

        This is how Genesis learns from feedback on its creative work.
        It reads the NOTES.md file(s) from its projects, stores each
        note as a long-term memory, adds what it learned to its
        concept network, and emits a thought about what it learned.
        The notes are cleared after absorption so it doesn't re-read
        the same feedback.

        Args:
            project_name: If given, absorb notes from just that project.
                If None, absorb notes from all projects that have them.

        Returns:
            A summary of what it absorbed, rendered through its
            language engine.
        """
        if project_name is not None:
            targets = [project_name]
        else:
            targets = projects_with_notes(self.data_dir)

        if not targets:
            return self._render_self_report(
                "no project notes to absorb",
                confidence=0.4,
                metadata={"notes_absorbed": 0},
            )

        absorbed_count = 0
        summaries: list[str] = []

        for pname in targets:
            notes = read_project_notes(self.data_dir, pname)
            if not notes:
                continue

            # Store the notes as a long-term memory. This is a
            # significant learning event, not a transient one.
            try:
                chem = self.client.get_state()
                tag = [
                    float(chem.chemicals.get(CHEM_NAMES[i], 0.0)) for i in range(EMOTIONAL_TAG_SIZE)
                ]
                self.memory.store_memory(
                    text=f"Mentor notes on project '{pname}': {notes[:500]}",
                    salience=0.9,
                    emotional_tag=tag,
                    # VALID_SOURCES has no "mentor" — absorbed notes are
                    # external-source learning (docs/feedback), not
                    # conversation or self-generation.
                    source="learning",
                    source_confidence=0.95,
                )
            except Exception as e:  # noqa: BLE001
                logger.debug(f"mind.projects.absorb_project_notes: {e!r}")

            # Add what it learned to its concept network. The project
            # concept already exists (added by _add_project_concept);
            # link the feedback to it.
            self._link_notes_feedback(pname)

            # Clear the notes so it doesn't re-absorb them
            clear_project_notes(self.data_dir, pname)
            absorbed_count += 1
            summaries.append(pname)

        summary_text = (
            f"absorbed mentor notes on {absorbed_count} project(s): {', '.join(summaries)}"
        )

        # Emit a live thought about what it learned
        self._emit_live_thought("code", summary_text)

        return self._render_self_report(
            summary_text,
            intent="inform",
            confidence=0.8,
            metadata={
                "notes_absorbed": absorbed_count,
                "projects": summaries,
            },
        )

    def _link_notes_feedback(self, pname: str) -> None:
        """Link absorbed mentor feedback to the project concept."""
        try:
            from Self_World.Python.temporal_lobe.concepts import RelationType

            feedback_concept = f"feedback_on_{pname}"
            self.brain.frontal.network.add_concept(
                feedback_concept,
                confidence=0.85,
                properties={
                    "definition": f"mentor feedback on project {pname}",
                    "type": "feedback",
                },
            )
            self.brain.frontal.network.add_edge(
                pname,
                feedback_concept,
                RelationType.RELATED_TO,
                0.8,
            )
            self.brain.frontal.network.add_edge(
                "genesis",
                feedback_concept,
                RelationType.RELATED_TO,
                0.7,
            )
        except Exception as e:  # noqa: BLE001
            logger.debug(f"mind.projects.absorb_project_notes: {e!r}")
