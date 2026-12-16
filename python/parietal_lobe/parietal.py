"""ParietalLobe — attention, the situation model, and spatial imagery.

The dorsal attention network (IPS substrate), the where/what-if world
model, and the spatial substrate (grid, scene, transforms, imagery)
live here.
"""

from __future__ import annotations

import re

from parietal_lobe.abstract_reasoning import AbstractReasoner
from parietal_lobe.attention import AttentionSystem
from parietal_lobe.correspondence import CorrespondenceLedger
from parietal_lobe.math import ParietalMath
from parietal_lobe.situation_model import SituationModel
from parietal_lobe.spatial_imagery import SpatialImagery
from temporal_lobe.concepts import RelationType


class ParietalLobe:
    """The parietal region: the where-pathway and attentional control.

    Attributes:
        attention: dorsal attention network — selects what reaches cortex.
        situation_model: the running model of the current scene.
        correspondence: truth-checking over that model — posteriors on
            whether propositions correspond to the state of affairs it
            has settled.
    """

    def __init__(self, network) -> None:
        self.network = network
        # Dorsal attention network — IPS substrate
        self.attention = AttentionSystem(network=network)
        # The running world model — entities, relations, affordances
        self.situation_model = SituationModel()
        # The correspondence ledger checks claims against this model —
        # truth lives where the described world is represented.
        self.correspondence = CorrespondenceLedger(self.situation_model)
        # The calculation faculty — the intraparietal number cortex.
        # Every domain detector and operator lives behind this facade.
        self.math = ParietalMath()
        # The depictive workspace — imagine and recognize spatial
        # transforms on an internal grid, grounded in the network.
        self.imagery = SpatialImagery(network=network)
        # Relational abstraction — content-free schemas over the
        # network's structure, upstream of the frontal analogy engine.
        self.abstract_reasoner = AbstractReasoner(network=network)

    # ── Calculation faculty ─────────────────────────────────────
    #
    # consider_math() is the parietal lobe's answer to "can you
    # compute this?": the domain detectors route the input to the
    # right faculty, the result is rendered, and the computation is
    # taught into the shared semantic network — the answer becomes
    # something she knows, not just something she said once.

    _INT_RE = re.compile(r"-?\d+\.?\d*")
    _BRACKET_RE = re.compile(r"\[([^\[\]]+)\]")

    def consider_math(self, text: str) -> str | None:
        """Compute a math-shaped input and teach the result.

        Returns the rendered answer when the input routed to a
        faculty and computed, else None. The computation is always
        recorded in the semantic network (origin ``calculated``) so
        deliberation can retrieve it.
        """
        m = self.math
        low = text.lower()

        # Detectors overlap — "area of polygon [...]" smells like
        # linear algebra to the bracket-happy detector. Every domain
        # whose detector fires gets a turn, in specificity order;
        # the first route that actually computes wins.
        routes = (
            (m.looks_like_calculus, "calculus", self._route_calculus),
            (m.looks_like_algebra, "algebra", self._route_algebra),
            (m.looks_like_trig, "trigonometry", self._route_trig),
            (m.looks_like_statistics, "statistics", self._route_statistics),
            (m.looks_like_geometry, "geometry", self._route_geometry),
            # Axioms before linear algebra — a Cayley table literal
            # [[0,1],[1,0]] is bracket-shaped and would otherwise be
            # claimed as a matrix determinant.
            (m.looks_like_axioms, "axioms", self._route_axioms),
            (m.looks_like_linear_algebra, "linear algebra", self._route_linear_algebra),
            (m.looks_like_analysis, "analysis", self._route_analysis),
            (m.looks_like_complex, "complex analysis", self._route_complex),
            (m.looks_like_number_theory, "number theory", self._route_number_theory),
            (m.looks_like_topology, "topology", self._route_topology),
            (m.looks_like_discrete, "discrete mathematics", self._route_discrete),
            (m.looks_like_group, "group theory", self._route_group),
            (m.looks_like_counting, "counting", self._route_counting),
            (m.looks_like_proof, "logic", self._route_proof),
            (m.looks_like_math, "arithmetic", lambda t, _low: m.evaluate(t)),
        )
        for detector, domain, router in routes:
            if not detector(text):
                continue
            try:
                result = router(text, low)
            except Exception:
                import logging

                logging.getLogger(__name__).debug(
                    "math route %s failed on %r", domain, text, exc_info=True
                )
                continue
            if result is None or not getattr(result, "ok", True):
                continue
            answer = self._render_result(result)
            if answer is None:
                continue
            self._teach_calculation(text, answer, domain)
            return answer
        return None

    # -- domain routers -------------------------------------------------

    def _route_calculus(self, text: str, low: str):
        m = self.math
        if "taylor" in low or "maclaurin" in low:
            return m.taylor_series(text)
        if "limit" in low:
            return None  # analysis's domain — let it take the turn
        if "slope" in low:
            at = re.search(r"(-?\d+\.?\d*)\s*$", text.strip())
            if at:
                return m.slope_at(text, float(at.group(1)))
            return None
        if "integral" in low or "integrate" in low or "antiderivative" in low:
            bounds = re.search(r"from\s+(-?\d+\.?\d*)\s+to\s+(-?\d+\.?\d*)", low)
            if bounds:
                return m.integrate_between(text, float(bounds.group(1)), float(bounds.group(2)))
            return m.integrate(text)
        return m.differentiate(text)

    def _route_algebra(self, text: str, low: str):
        m = self.math
        # Complex-flavored roots belong to the complex faculty —
        # decline so its later route claims them.
        if "root" in low and re.search(r"\bi\b|\bunity\b", low):
            return None
        # Named analysis methods belong to the analysis faculty —
        # decline so its later route claims them (the same courtesy
        # calculus pays "limit"). Without this the simplify fallback
        # below reads the question's words as symbols.
        if (
            "riemann" in low
            or "bisection" in low
            or "limit" in low
            or ("verify" in low and "limit" in low)
        ):
            return None
        if "simplify" in low:
            return m.simplify(text)
        if "expand" in low:
            return m.expand(text)
        if "factor" in low:
            return m.factor(text)
        # An equation gets solved; a bare expression gets simplified.
        return m.solve(text) if "=" in text else m.simplify(text)

    _FILLER_RE = re.compile(
        r"^\s*(?:please\s+)?(?:can you\s+|could you\s+)?"
        r"(?:what\s+is\s+|what's\s+|whats\s+|compute\s+|calculate\s+|"
        r"evaluate\s+|find\s+|convert\s+|tell me\s+)?",
        re.IGNORECASE,
    )

    @classmethod
    def _strip_filler(cls, text: str) -> str:
        return cls._FILLER_RE.sub("", text.strip())

    def _route_trig(self, text: str, low: str):
        m = self.math
        func = next(
            (f for f in ("sin", "cos", "tan", "sec", "csc", "cot") if re.search(rf"\b{f}\b", low)),
            None,
        )
        if func:
            angle = re.sub(rf"\b{func}\b", "", text, count=1, flags=re.IGNORECASE)
            angle = self._strip_filler(re.sub(r"\bof\b", " ", angle))
            return m.trig_ratio(func, angle)
        if "radian" in low or "degree" in low:
            # The target unit is the one named after "to"/"into"/"in";
            # absent that, convert away from whichever unit is named.
            target = re.search(r"\b(?:to|into|in)\s+(degrees?|radians?)\b", low)
            if target:
                to = "degrees" if target.group(1).startswith("deg") else "radians"
            else:
                to = "radians" if "degree" in low else "degrees"
            # convert_text wants the bare angle — "90 degrees", not
            # the whole question.
            angle = re.split(r"\s+(?:to|into|in)\s+", text, maxsplit=1)[0]
            angle = self._strip_filler(angle)
            return m.convert_angle(angle, to)
        nums = [float(n) for n in self._INT_RE.findall(text)]
        if len(nums) == 3:
            return m.triangle(nums)
        return None

    def _route_statistics(self, text: str, low: str):
        nums = [float(n) for n in self._INT_RE.findall(text)]
        if len(nums) < 2:
            return None
        # A named statistic ("skewness of ...", "the harmonic mean of
        # 2 and 8") answers directly; anything else falls through to
        # the full descriptive summary.
        named = self.math.statistic(low, nums)
        if named is not None:

            class _Named:
                ok = True
                output = str(named)

            return _Named()
        summary = self.math.summarize(nums)

        class _Summary:
            ok = True
            output = (
                f"n={summary.n} mean={summary.arithmetic_mean:.4g} "
                f"median={summary.median:.4g} sd={summary.standard_deviation:.4g}"
                + (
                    f" skew={summary.skewness:.4g}"
                    if summary.skewness is not None
                    else ""
                )
                + (
                    f" kurt={summary.kurtosis:.4g}"
                    if summary.kurtosis is not None
                    else ""
                )
                + f" sem={summary.standard_error:.4g}"
            )

        return _Summary()

    def _route_linear_algebra(self, text: str, low: str):
        m = self.math
        # The matrix text is the bracketed portion — strip the
        # question's words before the faculty parses it.
        mat = re.search(r"\[.*\]", text, re.DOTALL)
        mat_text = mat.group(0) if mat else text
        if "rank" in low:
            return m.matrix_rank(mat_text)
        if "solve" in low or "system" in low:
            mats = self._BRACKET_RE.findall(text)
            if len(mats) >= 2:
                return m.solve_system(mats[0], mats[1])
            return None
        if "multiply" in low or "product" in low:
            mats = self._BRACKET_RE.findall(text)
            if len(mats) >= 2:
                return m.matmul(mats[0], mats[1])
            return None
        return m.determinant(mat_text)

    def _route_group(self, text: str, low: str):
        m = self.math
        if "compose" in low or "product of" in low:
            # Cycle notations are parenthesized — the first two are
            # the operands, left then right.
            perms = re.findall(r"\([^()]*\d[^()]*\)", text)
            if len(perms) >= 2:
                return m.permutation_compose(perms[0], perms[1])
            return None
        if "order" in low:
            return m.permutation_order(text)
        if "orbit" in low:
            # "orbit of 2 under (0 1 2)" — the point's journey home.
            at = re.search(r"orbit\s+of\s+(\d+)", low)
            cyc = re.search(r"\([^()]*\d[^()]*\)", text)
            if at and cyc:
                from parietal_lobe.math.abstract_algebra import parse_perm

                p = parse_perm(cyc.group(0))
                if p is not None:
                    orbit = m.permutation_orbit(p, int(at.group(1)))
                    if orbit is not None:

                        class _Orbit:
                            ok = True
                            output = (
                                f"orbit of {at.group(1)} under "
                                f"{cyc.group(0)}: "
                                + " → ".join(map(str, orbit))
                                + f" → back to {orbit[0]}"
                            )

                        return _Orbit()
            return None
        return m.permutation_describe(text)

    def _route_axioms(self, text: str, low: str):
        from parietal_lobe.math.axioms import parse_table

        if "truth table" in low or "input/output" in low:
            return None
        if "klein" in low:
            return self.math.classify_klein()
        if "cyclic" in low or re.search(r"\bz_?\d+", low):
            n = next(
                (int(float(x)) for x in self._INT_RE.findall(low) if float(x) >= 1),
                0,
            )
            if n:
                return self.math.classify_cyclic(n)
        table = parse_table(text)
        if table is None:
            return None
        return self.math.classify_structure(table)

    def _route_proof(self, text: str, low: str):
        from parietal_lobe.math.proof import (
            has_entailment_marker,
            parse_entailment,
            parse_proposition,
        )

        entailed = parse_entailment(text)
        if entailed is not None:
            premises, goal = entailed
            # A named inference rule gets its name back — "by modus
            # ponens, Q" teaches the step, not just the verdict.
            if "modus ponens" in low or "affirming" in low:
                if len(premises) >= 2:
                    step = self.math.modus_ponens_step(premises[0], premises[1])
                    if step is not None:
                        from parietal_lobe.math.proof import render as _render_prop

                        class _Step:
                            ok = True
                            output = f"by modus ponens: {_render_prop(step)}"

                        return _Step()
            if "modus tollens" in low or "denying" in low:
                if len(premises) >= 2:
                    step = self.math.modus_tollens_step(premises[0], premises[1])
                    if step is not None:
                        from parietal_lobe.math.proof import render as _render_prop

                        class _Step:
                            ok = True
                            output = f"by modus tollens: {_render_prop(step)}"

                        return _Step()
            return self.math.entails(premises, goal)
        if has_entailment_marker(text):
            return None
        prop = parse_proposition(text)
        if prop is None:
            return None
        if (
            "satisf" in low
            or "consistent" in low
            or "possible" in low
            or re.search(r"\bholds?\b", low)
            or "realizable" in low
        ):
            return self.math.is_satisfiable(prop)
        return self.math.is_tautology(prop)

    def _route_analysis(self, text: str, low: str):
        m = self.math
        # "verify the limit … is L within epsilon ε" is a challenge,
        # not a limit evaluation — it must run before the bare
        # "limit" branch, which would read ε as the approach point.
        if "verify" in low and "limit" in low and ("epsilon" in low or "within" in low):
            vm = re.search(
                r"limit\s+(?:of\s+)?(.+?)\s+as\s+\w+\s*(?:to|→|->|approaches?)\s*(-?\d+\.?\d*)",
                text,
                re.IGNORECASE,
            )
            eps = re.search(r"epsilon\D*(-?\d+\.?\d*)", low) or re.search(
                r"within\s+(-?\d+\.?\d*)", low
            )
            claimed = re.search(r"(?:is|=)\s*(-?\d+\.?\d*)", low)
            if vm and eps and claimed:
                from parietal_lobe.math.real_analysis import fn_of

                return m.verify_limit_claim(
                    fn_of(vm.group(1).strip()),
                    float(vm.group(2)),
                    float(claimed.group(1)),
                    float(eps.group(1)),
                )
            return None
        if "limit" in low:
            at = re.search(r"(-?\d+\.?\d*)\s*$", text.strip())
            if not at:
                return None
            # limit() wants the bare expression — the words between
            # "limit of" and "as x approaches N" are not math.
            mexpr = re.search(
                r"limit\s+(?:of\s+)?(.+?)\s+"
                r"(?:as|approaches?|when|tends?\s+to)\b",
                text,
                re.IGNORECASE,
            )
            expr = mexpr.group(1) if mexpr else self._strip_filler(text)
            return m.limit(expr, float(at.group(1)))
        # Named numeric methods on an expression run before the
        # generic "from…to" integral fallback — they own that phrasing
        # too: "riemann sum of x^2 from 0 to 1", "root of x^2-4
        # between 0 and 3", "verify the limit of x^2 as x→2 is 4
        # within epsilon 0.01".
        if "riemann" in low:
            rm = re.search(
                r"riemann(?:\s+sum)?\s+(?:of|for|under)\s+(.+?)\s+from\s+", text, re.IGNORECASE
            )
            fb = re.search(r"from\s+(-?\d+\.?\d*)\s+to\s+(-?\d+\.?\d*)", low)
            if rm and fb:
                from parietal_lobe.math.real_analysis import fn_of

                area = m.riemann_area(
                    fn_of(rm.group(1).strip()), float(fb.group(1)), float(fb.group(2))
                )

                class _Riemann:
                    ok = True
                    output = f"riemann sum ≈ {area:.6g}"

                return _Riemann()
            return None
        if ("root" in low or "zero" in low or "bisection" in low) and "between" in low:
            bt = re.search(r"between\s+(-?\d+\.?\d*)\s+and\s+(-?\d+\.?\d*)", low)
            em = re.search(r"(?:of|for)\s+(.+?)\s+between\s+", text, re.IGNORECASE) or re.search(
                r"(?:root|zero|bisection)\s+(?:of\s+|for\s+)?(.+?)\s+between\s+",
                text,
                re.IGNORECASE,
            )
            if bt and em:
                from parietal_lobe.math.real_analysis import fn_of

                root = m.find_root_bisection(
                    fn_of(em.group(1).strip()), float(bt.group(1)), float(bt.group(2))
                )
                if root is not None:

                    class _Root:
                        ok = True
                        output = f"root ≈ {root:.6g} (bisection on [{bt.group(1)}, {bt.group(2)}])"

                    return _Root()
            return None
        bounds = re.search(r"from\s+(-?\d+\.?\d*)\s+to\s+(-?\d+\.?\d*)", low)
        if bounds:
            return m.numeric_integral(text, float(bounds.group(1)), float(bounds.group(2)))
        if "plot" in low or "graph" in low:
            bounds = re.search(r"(-?\d+\.?\d*)\s+to\s+(-?\d+\.?\d*)", low)
            lo, hi = (float(bounds.group(1)), float(bounds.group(2))) if bounds else (-10.0, 10.0)
            return m.plot(text, lo, hi)
        return None

    def _route_complex(self, text: str, low: str):
        m = self.math
        if "root" in low or "unity" in low:
            # n lives before "roots" — digits inside the target
            # ("roots of 16i") are the radicand, not the order.
            head = low.split("root", 1)[0]
            n = next((int(float(x)) for x in self._INT_RE.findall(head) if float(x) > 1), 0)
            if not n:
                ordinal = re.search(
                    r"\b(first|second|third|cube|square|fourth|fifth|sixth|"
                    r"seventh|eighth|ninth|tenth)\b",
                    head,
                )
                n = (
                    {
                        "first": 1,
                        "second": 2,
                        "third": 3,
                        "cube": 3,
                        "square": 2,
                        "fourth": 4,
                        "fifth": 5,
                        "sixth": 6,
                        "seventh": 7,
                        "eighth": 8,
                        "ninth": 9,
                        "tenth": 10,
                    }.get(ordinal.group(1), 0)
                    if ordinal
                    else 0
                )
            if not n:
                order = re.search(r"\border\s+(\d+)", low)
                n = int(order.group(1)) if order else 0
            if n:
                # "nth roots of X" for X ≠ unity is complex_roots —
                # bare "nth roots"/"roots of unity" stays roots_of_unity.
                mroots = re.search(r"roots?\s+of\s+(.+)$", text.strip(), re.IGNORECASE)
                target = mroots.group(1).strip().rstrip("?.") if mroots else ""
                if target and "unity" not in low and target not in ("1", "one"):
                    return m.complex_roots(target, n)
                return m.roots_of_unity(n)
            return None
        if "power" in low or "**" in low or "^" in low:
            nums = self._INT_RE.findall(low)
            if nums:
                return m.complex_power(text, int(float(nums[-1])))
        return m.complex_describe(text)

    def _route_number_theory(self, text: str, low: str):
        m = self.math
        nums = [int(float(x)) for x in self._INT_RE.findall(low)]
        if "prime" in low:
            return m.is_prime(nums[-1]) if nums else None
        if "chinese" in low or "remainder" in low:
            # "x ≡ 2 (mod 3), x ≡ 3 (mod 5)" — (residue, modulus) pairs.
            pairs = [
                (int(r), int(mod))
                for r, mod in re.findall(r"≡\s*(-?\d+)\s*\(?\s*mod\s*(\d+)\s*\)?", low)
            ]
            if len(pairs) < 2:
                pairs = [(int(r), int(mod)) for r, mod in re.findall(r"(-?\d+)\s*mod\s*(\d+)", low)]
            if len(pairs) >= 2:
                return m.chinese_remainder(pairs)
            return None
        if "congruence" in low or " mod " in f" {low} ":
            if len(nums) >= 3:
                return m.solve_congruence(nums[-3], nums[-2], nums[-1])
            return None
        if "gcd" in low or "greatest common" in low:
            if len(nums) >= 2:
                return m.gcd(nums[-2], nums[-1])
            return None
        if "factor" in low:
            return m.factor_number(nums[-1]) if nums else None
        if "totient" in low or "euler" in low or re.search(r"\bphi\b", low):
            return m.totient_count(nums[-1]) if nums else None
        return None

    def _route_topology(self, text: str, low: str):
        if "euler" in low or "characteristic" in low:
            nums = [int(float(x)) for x in self._INT_RE.findall(low)]
            if len(nums) >= 3:
                return self.math.euler_characteristic(nums[-3], nums[-2], nums[-1])
        return None

    def _route_geometry(self, text: str, low: str):
        m = self.math
        # Coordinate lists arrive bracketed — hand the faculty the
        # bracketed portion, not the question's words.
        mat = re.search(r"\[.*\]", text, re.DOTALL)
        mat_text = mat.group(0) if mat else text
        if "inside" in low:
            # The point is the first bracketed group; the polygon is
            # the outer [[...]] block that follows it.
            point = self._BRACKET_RE.search(text)
            poly = re.search(r"\[\[.*\]\]", text, re.DOTALL)
            if point and poly:
                return m.point_inside(point.group(1), poly.group(0))
            return None
        if "hull" in low:
            return m.convex_hull(mat_text)
        if "area" in low:
            return m.polygon_area(mat_text)
        if "distance" in low:
            return m.distance(mat_text)
        return None

    def _route_discrete(self, text: str, low: str):
        m = self.math
        if "connect" in low or "graph" in low:
            return m.graph_connected(text)
        if "relation" in low or "property" in low or "symmetric" in low or "transitive" in low:
            return m.relation_properties(text)
        return None

    def _route_counting(self, text: str, low: str):
        m = self.math
        nums = [int(float(x)) for x in self._INT_RE.findall(low) if float(x) >= 0]
        if "derangement" in low:
            return m.derangements(nums[-1]) if nums else None
        if "choose" in low or "combination" in low:
            if len(nums) >= 2:
                return m.choose(nums[-2], nums[-1])
            return None
        if "arrange" in low or "permutation" in low:
            return m.arrange(nums[-1], nums[-2] if len(nums) >= 2 else None) if nums else None
        if "multinomial" in low:
            counts = [int(float(x)) for x in self._INT_RE.findall(low) if float(x) > 0]
            return m.multinomial_count(counts) if len(counts) >= 2 else None
        if "stirling" in low or ("partition" in low and "into" in low):
            if len(nums) >= 2:
                return m.stirling_partitions(nums[-2], nums[-1])
            return None
        if (
            "stars and bars" in low
            or "stars-bars" in low
            or ("identical" in low and "bin" in low)
            or "ways to put" in low
        ):
            if len(nums) >= 2:
                return m.stars_and_bars(nums[-2], nums[-1])
            return None
        return None

    # -- result rendering and teaching ---------------------------------

    @staticmethod
    def _render_result(result) -> str | None:
        """Pull a speakable answer out of any faculty result type."""
        output = getattr(result, "output", None)
        if output:
            return str(output)
        value = getattr(result, "value", None)
        if value is not None:
            expr = getattr(result, "expression", "")
            return f"{expr} = {value}".strip(" =")
        summary = getattr(result, "summary", None)
        if summary:
            return str(summary)
        return None

    def _teach_calculation(self, text: str, answer: str, domain: str) -> None:
        """Write the computation into the semantic network.

        The question and its answer become related concepts — she
        knows the result the way she knows a seen scene: as a fact
        her memory can walk back to.
        """
        expr = re.sub(r"\s+", " ", text.strip())[:80]
        ans = answer[:80]
        if not expr or not ans:
            return
        try:
            self.network.add_concept(f"{domain} question", origin="calculated")
            self.network.add_concept(expr, origin="calculated")
            self.network.add_concept(ans, origin="calculated")
            self.network.add_edge(
                expr,
                ans,
                RelationType.RELATED_TO,
                weight=0.9,
                origin="calculated",
            )
            self.network.add_edge(
                f"{domain} question",
                expr,
                RelationType.RELATED_TO,
                weight=0.7,
                origin="calculated",
            )
        except Exception:
            import logging

            logging.getLogger(__name__).debug("math result teaching failed", exc_info=True)
