"""Cognitive routing for the native parietal mathematics faculties.

This module is the language-facing bridge between the mind's mathematical
reasoning entry point and the domain faculties in this package. It accepts
only explicit, supported operation forms; it never guesses missing operands
or substitutes a numerical estimate for an exact result.
"""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class ParietalAnswer:
    """A domain-faculty result normalized for the frontal reasoning layer."""

    operation: str
    answer: str
    steps: list[str] = field(default_factory=list)
    success: bool = True


def _answer(result: Any, operation: str | None = None) -> ParietalAnswer:
    """Normalize the shared result contract used by the parietal faculties."""
    ok = bool(result.ok)
    output = (
        result.output
        if ok
        else (result.error or "The mathematical faculty could not solve that form.")
    )
    steps = [f"{operation or result.operation}: {result.input}"]
    if result.data:
        steps.append(f"Result data: {result.data}")
    return ParietalAnswer(operation or result.operation, output, steps, ok)


def _literal_after(text: str, start: int = 0) -> tuple[str, int] | None:
    """Return one balanced Python-literal bracket expression and its end."""
    opening = next((i for i in range(start, len(text)) if text[i] in "[({"), None)
    if opening is None:
        return None
    pairs = {"[": "]", "(": ")", "{": "}"}
    stack: list[str] = []
    for index in range(opening, len(text)):
        char = text[index]
        if char in pairs:
            stack.append(pairs[char])
        elif char in "])}":
            if not stack or stack.pop() != char:
                return None
            if not stack:
                return text[opening : index + 1], index + 1
    return None


def _integer_values(text: str) -> list[int]:
    return [int(value) for value in re.findall(r"(?<![.\w])-?\d+(?![.\w])", text)]


def route_parietal_math(question: str, faculty: Any | None = None) -> ParietalAnswer | None:
    """Route a clearly expressed higher-math question to its native faculty.

    Returning None means this router does not own the request, allowing the
    existing arithmetic/algebra/proof/discovery pathway to handle it.
    ``faculty`` is the region's shared ``ParietalMath``; when omitted a
    fresh facade is built for standalone use.
    """
    text = question.strip()
    lower = text.lower()
    if not text:
        return None

    # The facade is the native parietal API. These operations are dispatched
    # here before the narrower frontal expression solver.
    if faculty is None:
        from . import ParietalMath

        faculty = ParietalMath()

    # Foundational arithmetic: only explicit calculation language or
    # operator-bearing expressions enter the exact arithmetic faculty.
    arithmetic_text = text
    spoken_operations = (
        (r"\badd\s+(.+?)\s+and\s+(.+?)[?.!]*$", r"\1 + \2"),
        (r"\bsubtract\s+(.+?)\s+from\s+(.+?)[?.!]*$", r"\2 - \1"),
        (r"\bmultiply\s+(.+?)\s+by\s+(.+?)[?.!]*$", r"\1 * \2"),
        (r"\bdivide\s+(.+?)\s+by\s+(.+?)[?.!]*$", r"\1 / \2"),
        (r"\b(-?\d+(?:\.\d+)?)\s*percent\s+of\s+(-?\d+(?:\.\d+)?)[?.!]*$", r"(\1 / 100) * \2"),
        (r"\b(-?\d+(?:\.\d+)?)%\s*of\s*(-?\d+(?:\.\d+)?)[?.!]*$", r"(\1 / 100) * \2"),
        (r"\bhalf\s+of\s+(-?\d+(?:\.\d+)?)[?.!]*$", r"\1 / 2"),
        (r"\bdouble\s+(-?\d+(?:\.\d+)?)[?.!]*$", r"\1 * 2"),
        (r"\btriple\s+(-?\d+(?:\.\d+)?)[?.!]*$", r"\1 * 3"),
        (r"\bsquare\s+root\s+of\s+(-?\d+(?:\.\d+)?)[?.!]*$", r"sqrt(\1)"),
        (r"(-?\d+(?:\.\d+)?)\s+to\s+the\s+power\s+of\s+(-?\d+(?:\.\d+)?)[?.!]*$", r"\1 ** \2"),
        (r"\bsquare\s+of\s+(-?\d+(?:\.\d+)?)[?.!]*$", r"\1 ** 2"),
        (r"\bcube\s+of\s+(-?\d+(?:\.\d+)?)[?.!]*$", r"\1 ** 3"),
    )
    for pattern, replacement in spoken_operations:
        normalized = re.sub(pattern, replacement, lower)
        if normalized != lower:
            arithmetic_text = normalized
            break

    matrix_language = any(
        term in lower
        for term in (
            "matrix",
            "matrices",
            "determinant",
            "matrix rank",
            "rank of",
            "linear system",
            "transpose",
            "inverse",
            "trace",
            "dot product",
            "inner product",
            "vector",
            "cross product",
        )
    )
    arithmetic_cue = re.search(
        r"\b(calculate|compute|evaluate|add|subtract|"
        r"multiply|divide|plus|minus|times|divided by|square root|sqrt|"
        r"raised to|power of|percent|fraction|half|halves|thirds?|quarters?|"
        r"double|triple|square of|cube of)\b",
        lower,
    )
    question_arithmetic_match = re.match(r"^(?:what is|what's)\s+(.+)$", lower)
    if question_arithmetic_match is not None:
        candidate = question_arithmetic_match.group(1)
        domain_terms = (
            "mean",
            "average",
            "median",
            "variance",
            "standard deviation",
            "matrix",
            "determinant",
            "rank",
            "limit",
            "sin",
            "cos",
            "tan",
            "complex",
            "prime",
            "factor",
            "topology",
            "permutation",
            "relation",
            "euler characteristic",
        )
        is_question_arithmetic = (
            bool(re.search(r"\d", candidate))
            and bool(
                re.search(
                    r"[+*/%^]|\b(plus|minus|times|divided|percent|power|sqrt)\b",
                    candidate,
                )
            )
            and not any(term in candidate for term in domain_terms)
        )
    else:
        is_question_arithmetic = False
    arithmetic_expression = not re.search(r"[a-zA-Z]", lower) and bool(
        re.search(r"\d\s*[+*/%^()]|[+*/%^()]\s*\d", lower)
    )
    symbolic_input = re.search(r"\b(?:[t-z]|pi|e)\b", lower)
    if (
        (
            arithmetic_cue
            or arithmetic_expression
            or is_question_arithmetic
            or arithmetic_text != text
        )
        and not symbolic_input
        and not matrix_language
    ):
        result = faculty.evaluate(arithmetic_text)
        if result.ok:
            return ParietalAnswer(
                "arithmetic",
                str(result.value),
                [f"{result.expression} = {result.value}"],
            )
        if arithmetic_cue and result.error != "no arithmetic found":
            return ParietalAnswer("arithmetic", result.error, [result.expression], success=False)

    # Explicit magnitude estimation: the approximate number system
    # reports its mean and scalar spread instead of an exact answer.
    estimation = re.search(
        r"\b(?:estimate|approximate)(?:\s+(?:the\s+)?(?:magnitude|size|number|quantity))?"
        r"(?:\s+of)?\s+(-?\d+(?:\.\d+)?)\b",
        lower,
    )
    if estimation is not None:
        value = float(estimation.group(1))
        if value < 0:
            return ParietalAnswer(
                "number sense",
                "magnitude estimation needs a non-negative quantity",
                success=False,
            )
        estimate, spread = faculty.estimate(value)
        if spread == 0.0:
            answer = f"{estimate:g} (exact, within the subitizing range)"
        else:
            answer = f"about {estimate:g} (±{spread:g})"
        return ParietalAnswer(
            "number sense",
            answer,
            [f"estimate={estimate:g}", f"spread={spread:g}"],
        )

    # Basic number sense compares magnitudes without pretending its
    # approximate faculty is exact arithmetic outside the subitizing range.
    comparison = re.search(
        r"\b(?:compare|which is larger|which is greater|which is smaller|which is less)\b"
        r".*?(-?\d+(?:\.\d+)?).*?(-?\d+(?:\.\d+)?)",
        lower,
    )
    ordered_comparison = re.search(
        r"\bis\s+(-?\d+(?:\.\d+)?)\s+(greater|larger|less|smaller)\s+than\s+(-?\d+(?:\.\d+)?)\b",
        lower,
    )
    if comparison is not None or ordered_comparison is not None:
        if ordered_comparison is not None:
            left, _, right = ordered_comparison.groups()
            left_value, right_value = float(left), float(right)
            result_relation = (
                "greater"
                if left_value > right_value
                else "less"
                if left_value < right_value
                else "equal"
            )
            judgment = faculty.compare(left_value, right_value)
            answer = f"{left_value:g} is {result_relation} than {right_value:g}"
        else:
            assert comparison is not None
            left, right = map(float, comparison.groups())
            judgment = faculty.compare(left, right)
            answer = f"{judgment.a:g} is {judgment.relation} than {judgment.b:g}"
        return ParietalAnswer(
            "number sense",
            answer,
            [f"confidence={judgment.confidence:.3f}", f"exact={judgment.exact}"],
        )

    # Symbolic algebra and calculus retain their native expression trees.
    algebra_cue = re.search(r"\b(simplify|expand|factor(?:ize)?|solve)\b", lower)
    symbolic_factor = ("factor" not in lower and "factorize" not in lower) or re.search(
        r"\b[a-zA-Z]\b", lower.split("factor", 1)[-1]
    )
    if (
        algebra_cue
        and symbolic_factor
        and re.search(r"[a-zA-Z]", lower)
        and "[[" not in text
        and not re.search(r"\b(mod|modulo|congruence)\b", lower)
    ):
        if re.search(r"\bsimplify\b", lower):
            return _answer(faculty.simplify(text), "algebra")
        if re.search(r"\bexpand\b", lower):
            return _answer(faculty.expand(text), "algebra")
        if re.search(r"\bsolve\b", lower):
            return _answer(faculty.solve(text), "algebra")
        return _answer(faculty.factor(text), "algebra")

    # Statistics accepts an explicit numeric collection; it never invents
    # a sample from surrounding prose. The two-value means (Heronian,
    # Heinz, Lehmer) take scalars instead of a collection.
    if re.search(
        r"\b(mean|average|median|mode|midrange|variance|standard deviation|"
        r"standard error|summarize|skewness|kurtosis|moment|deviation|"
        r"coefficient of variation|trimmed|percentile|quartile|range|"
        r"sample means|sampling distribution|central limit|heronian|"
        r"heinz|lehmer)\b",
        lower,
    ):
        literal = _literal_after(text)
        if literal is None:
            # Two-value means: "heronian mean of 3 and 5".
            nums = [float(v) for v in re.findall(r"(?<![\w.])-?\d+(?:\.\d+)?(?![\w.])", text)]
            if "heronian" in lower and len(nums) >= 2:
                try:
                    value = faculty.heronian_mean(nums[0], nums[1])
                except ValueError as error:
                    return ParietalAnswer("statistics", str(error), success=False)
                return ParietalAnswer(
                    "statistics",
                    f"heronian mean = {value:g}",
                    [f"a = {nums[0]:g}, b = {nums[1]:g}"],
                )
            if "heinz" in lower and len(nums) >= 2:
                tm = re.search(r"\bt\s*=\s*(-?[\d.]+)", lower)
                t = float(tm.group(1)) if tm else 0.5
                try:
                    value = faculty.heinz_mean(nums[0], nums[1], t)
                except ValueError as error:
                    return ParietalAnswer("statistics", str(error), success=False)
                return ParietalAnswer(
                    "statistics",
                    f"heinz mean (t = {t:g}) = {value:g}",
                    [f"a = {nums[0]:g}, b = {nums[1]:g}"],
                )
            if "lehmer" in lower and len(nums) >= 2:
                pm = re.search(r"\bp\s*=\s*(-?[\d.]+)", lower)
                if pm is None:
                    return ParietalAnswer(
                        "statistics",
                        "the Lehmer mean needs its order — write p=<number>.",
                        success=False,
                    )
                try:
                    value = faculty.lehmer_mean(nums[0], nums[1], float(pm.group(1)))
                except ValueError as error:
                    return ParietalAnswer("statistics", str(error), success=False)
                return ParietalAnswer(
                    "statistics",
                    f"lehmer mean (p = {pm.group(1)}) = {value:g}",
                    [f"a = {nums[0]:g}, b = {nums[1]:g}"],
                )
        if literal is not None:
            try:
                values = ast.literal_eval(literal[0])
                if not isinstance(values, (list, tuple)) or not values:
                    raise ValueError("provide a non-empty numeric list")
                numeric = [float(value) for value in values]
            except (SyntaxError, ValueError, TypeError) as error:
                return ParietalAnswer("statistics", str(error), success=False)
            summary = faculty.summarize(numeric)
            try:
                if "standard error" in lower:
                    answer = f"standard error = {faculty.standard_error(numeric):g}"
                elif "median absolute deviation" in lower or re.search(r"\bmad\b", lower):
                    answer = (
                        "median absolute deviation = "
                        f"{faculty.median_absolute_deviation(numeric):g}"
                    )
                elif "coefficient of variation" in lower or re.search(r"\bcv\b", lower):
                    answer = (
                        f"coefficient of variation = {faculty.coefficient_of_variation(numeric):g}"
                    )
                elif "trimmed" in lower:
                    prop = 0.1
                    pm = re.search(r"(\d+(?:\.\d+)?)\s*%", lower)
                    if pm:
                        prop = float(pm.group(1)) / 100.0
                    answer = f"trimmed mean = {faculty.trimmed_mean(numeric, prop):g}"
                elif "skewness" in lower:
                    answer = f"skewness = {faculty.skewness(numeric):g}"
                elif "kurtosis" in lower:
                    excess = "excess" in lower
                    answer = (
                        f"{'excess ' if excess else ''}kurtosis = "
                        f"{faculty.kurtosis(numeric, excess=excess):g}"
                    )
                elif "moment" in lower:
                    km = re.search(
                        r"(\d+)(?:st|nd|rd|th)?\s+(?:raw\s+|central\s+)?moment"
                        r"|moment\s+(?:of\s+order\s+|order\s+)?(\d+)",
                        lower,
                    )
                    if km is None:
                        return ParietalAnswer(
                            "statistics",
                            "name the moment's order — '3rd moment' or 'moment of order 3'.",
                            success=False,
                        )
                    k = int(km.group(1) or km.group(2))
                    if "raw" in lower:
                        answer = f"raw moment {k} = {faculty.raw_moment(numeric, k):g}"
                    else:
                        answer = f"central moment {k} = {faculty.central_moment(numeric, k):g}"
                elif "percentile" in lower or "quartile" in lower:
                    qm = re.search(r"(\d+(?:\.\d+)?)\s*(?:st|nd|rd|th)?\s*percentile", lower)
                    q = float(qm.group(1)) if qm else 50.0
                    answer = f"{q:g}th percentile = {faculty.percentile(numeric, q):g}"
                elif re.search(r"\brange\b", lower):
                    answer = f"range = {faculty.data_range(numeric):g}"
                elif (
                    "sample means" in lower
                    or "sampling distribution" in lower
                    or "central limit" in lower
                ):
                    sm = re.search(r"(?:of\s+)?size\s+(\d+)", lower)
                    if sm is None:
                        return ParietalAnswer(
                            "statistics",
                            "resampling needs a sample size — 'of size N'.",
                            success=False,
                        )
                    n = int(sm.group(1))
                    means = faculty.sampling_means(numeric, n)
                    lo, hi = min(means), max(means)
                    avg = sum(means) / len(means)
                    answer = (
                        f"{len(means)} resamples of size {n}: means ran "
                        f"{lo:.4g}–{hi:.4g}, averaging {avg:.4g} — "
                        f"the data's own mean is {faculty.mean(numeric):g}"
                    )
                elif "median" in lower:
                    answer = f"median = {summary.median:g}"
                elif "mode" in lower:
                    answer = f"mode = {faculty.mean(numeric, kind='mode'):g}"
                elif "midrange" in lower:
                    answer = f"midrange = {faculty.mean(numeric, kind='midrange'):g}"
                elif "variance" in lower:
                    answer = f"population variance = {summary.variance:g}"
                elif "standard deviation" in lower:
                    answer = f"population standard deviation = {summary.standard_deviation:g}"
                elif "summarize" in lower:
                    answer = str(summary)
                else:
                    answer = f"arithmetic mean = {faculty.mean(numeric):g}"
            except (ValueError, ZeroDivisionError) as error:
                return ParietalAnswer("statistics", str(error), success=False)
            return ParietalAnswer("statistics", answer, [f"Values: {numeric}"])

    # Calculus: keep symbolic differentiation and antiderivatives in the
    # native expression-tree faculty rather than sending them to arithmetic.
    # Calculus at a point, as a series, and as a definite integral —
    # the change faculty's finer instruments. Explicit numeric
    # bounds are required; prose about slopes stays unrouted.
    slope = re.search(
        r"\bslope\s+(?:of\s+)?(.+?)\s+at\s+(?:x\s*=\s*)?(-?\d+(?:\.\d+)?)\b[?.!]*$",
        lower,
    )
    if slope:
        return _answer(faculty.slope_at(slope.group(1), float(slope.group(2))), "calculus")

    taylor = re.search(
        r"\btaylor(?:\s+series)?(?:\s+of\s+|\s+)?(.+?)"
        r"(?:\s+(?:around|about|at)\s+(?:x\s*=\s*)?(-?\d+(?:\.\d+)?))?\s*[?.!]*$",
        lower,
    )
    if taylor and "taylor" in lower:
        at = float(taylor.group(2)) if taylor.group(2) else 0.0
        return _answer(faculty.taylor_series(taylor.group(1), at), "calculus")

    definite = re.search(
        r"\b(?:integral of|integrate)\s+(.+?)\s+from\s+(-?\d+(?:\.\d+)?)\s+to\s+"
        r"(-?\d+(?:\.\d+)?)\b",
        lower,
    )
    if definite:
        return _answer(
            faculty.numeric_integral(
                definite.group(1),
                float(definite.group(2)),
                float(definite.group(3)),
            ),
            "calculus",
        )

    if re.search(r"\b(differentiate|derivative|integral|integrate|antiderivative)\b", lower):
        if re.search(r"\b(differentiate|derivative)\b", lower):
            return _answer(faculty.differentiate(text), "calculus")
        return _answer(faculty.integrate(text), "calculus")

    # Trigonometry: explicit ratio and angle; angle parsing remains in trig.py.
    trig = re.search(r"\b(sin|cos|tan|asin|acos|atan)\s*(?:of\s*)?(.+?)\s*[?.!]*$", lower)
    if trig and "limit" not in lower and any(token in lower for token in ("sin", "cos", "tan")):
        trig_result = faculty.trig_ratio(trig.group(1), trig.group(2))
        return _answer(trig_result, "trigonometry")

    # Angle conversion and triangle solving share the native trig faculty.
    conversion = re.search(
        r"\b(?:convert\s+)?(.+?)\s+to\s+(degrees?|deg|radians?|rad)\b[?.!]*$",
        lower,
    )
    if conversion and any(unit in lower for unit in ("degree", "deg", "radian", "rad")):
        target = "degrees" if conversion.group(2).startswith(("deg", "degree")) else "radians"
        return _answer(faculty.convert_angle(conversion.group(1), target), "trigonometry")
    if "triangle" in lower and "side" in lower:
        side_text = re.search(r"\bsides?\b(.*)$", lower)
        sides = (
            [float(value) for value in re.findall(r"(?<![\w.])-?\d+(?:\.\d+)?", side_text.group(1))]
            if side_text
            else []
        )
        return _answer(faculty.triangle(sides), "trigonometry")

    # Linear algebra: dispatch supported matrix operations through the
    # exact Fraction-based faculty. Each operand must be an explicit literal.
    matrix_cue = any(
        word in lower
        for word in (
            "determinant",
            "matrix rank",
            "rank of",
            "matrix",
            "matrices",
            "linear system",
            "solve the system",
            "transpose",
            "inverse",
            "trace",
            "dot product",
            "inner product",
            "vector",
            "cross product",
        )
    )
    if matrix_cue or "[[" in text:
        from .linear_algebra import (
            determinant_text,
            inverse_text,
            matmul_text,
            matrix_add_text,
            matrix_scale_text,
            trace_text,
            transpose_text,
            vector_add_text,
            vector_cross_text,
            vector_dot_text,
        )

        first = _literal_after(text)
        if first is None:
            return ParietalAnswer("linear algebra", "A matrix literal is required.", success=False)
        matrix, first_end = first
        if "transpose" in lower:
            return _answer(transpose_text(matrix), "linear algebra")
        if "inverse" in lower:
            return _answer(inverse_text(matrix), "linear algebra")
        if "trace" in lower:
            return _answer(trace_text(matrix), "linear algebra")
        if "cross product" in lower:
            second = _literal_after(text, first_end)
            if second is None:
                return ParietalAnswer(
                    "linear algebra",
                    "Two 3D vector literals are required for a cross product.",
                    success=False,
                )
            return _answer(vector_cross_text(matrix, second[0]), "linear algebra")
        if "dot product" in lower or "inner product" in lower:
            second = _literal_after(text, first_end)
            if second is None:
                return ParietalAnswer(
                    "linear algebra",
                    "Two vector literals are required for a dot product.",
                    success=False,
                )
            return _answer(vector_dot_text(matrix, second[0]), "linear algebra")
        if "vector" in lower and ("add" in lower or "subtract" in lower):
            second = _literal_after(text, first_end)
            if second is None:
                return ParietalAnswer(
                    "linear algebra",
                    "Two vector literals are required for vector addition.",
                    success=False,
                )
            return _answer(
                vector_add_text(matrix, second[0], subtract="subtract" in lower),
                "linear algebra",
            )
        if re.search(r"\bmatri(?:x|ces)\b", lower) and ("add" in lower or "subtract" in lower):
            second = _literal_after(text, first_end)
            if second is None:
                return ParietalAnswer(
                    "linear algebra",
                    "Two matrix literals are required for matrix addition.",
                    success=False,
                )
            return _answer(
                matrix_add_text(matrix, second[0], subtract="subtract" in lower),
                "linear algebra",
            )
        if ("scale" in lower or "scalar" in lower) and "matrix" in lower:
            scalar = re.search(r"\bby\s+(-?\d+(?:/\d+)?(?:\.\d+)?)\b", lower)
            if scalar is None:
                return ParietalAnswer(
                    "linear algebra", "An explicit rational scalar is required.", success=False
                )
            return _answer(matrix_scale_text(matrix, scalar.group(1)), "linear algebra")
        if "multiply" in lower or "matrix product" in lower:
            second = _literal_after(text, first_end)
            if second is None:
                return ParietalAnswer(
                    "linear algebra",
                    "Two matrix literals are required for multiplication.",
                    success=False,
                )
            return _answer(matmul_text(matrix, second[0]), "linear algebra")
        if "solve" in lower or "linear system" in lower:
            second = _literal_after(text, first_end)
            if second is None:
                return ParietalAnswer(
                    "linear algebra", "A right-hand-side vector literal is required.", success=False
                )
            return _answer(faculty.solve_system(matrix, second[0]), "linear algebra")
        if "determinant" in lower or re.search(r"\bdet\b", lower):
            return _answer(determinant_text(matrix), "linear algebra")
        if "rank" in lower:
            return _answer(faculty.matrix_rank(matrix), "linear algebra")

    # Abstract algebra: cycle notation is the input language of this faculty.
    has_group_words = re.search(
        r"\b(permutation|cycle|cycles|order of|orbit|subgroup|generated)\b", lower
    )
    has_cycle_literal = re.search(r"\(\s*\d+(?:\s+\d+)+\s*\)", lower)
    if has_group_words and has_cycle_literal:
        if "generated" in lower or "subgroup" in lower:
            cycles = re.findall(r"\(\s*\d+(?:\s+\d+)+\s*\)", text)
            return _answer(faculty.permutation_generated(cycles), "abstract algebra")
        if "orbit" in lower:
            start = re.search(r"\bfrom\s+(-?\d+)\b", lower)
            return _answer(
                faculty.permutation_orbit(text, int(start.group(1)) if start else None),
                "abstract algebra",
            )
        if "order" in lower:
            return _answer(faculty.permutation_order(text), "abstract algebra")
        return _answer(faculty.permutation_describe(text), "abstract algebra")

    # Permutation composition: two cycle-notation literals joined by
    # "then"/"compose"/"followed by".
    compose = re.search(
        r"\(\s*\d+(?:\s+\d+)+\s*\).*?(?:then|compose[sd]?|followed by)\s*"
        r"\(\s*\d+(?:\s+\d+)+\s*\)",
        lower,
    )
    if compose:
        cycles = re.findall(r"\(\s*\d+(?:\s+\d+)+\s*\)", text)
        if len(cycles) >= 2:
            return _answer(faculty.permutation_compose(cycles[0], cycles[1]), "abstract algebra")

    # Verifying a claimed limit answers the epsilon challenge directly;
    # it must be tried before the plain "limit of ... at ..." form.
    verify_limit = re.search(
        r"\bverify\s+(?:that\s+)?(?:the\s+)?limit\s+of\s+(.+?)\s+at\s+"
        r"(?:x\s*=\s*)?(-?\d+(?:\.\d+)?)\s+is\s+(-?\d+(?:\.\d+)?)",
        lower,
    )
    if verify_limit:
        return _answer(
            faculty.verify_limit(
                verify_limit.group(1).strip(),
                float(verify_limit.group(2)),
                float(verify_limit.group(3)),
            ),
            "real analysis",
        )

    # Real analysis: explicit point of approach is required for a limit.
    limit = re.search(
        r"\blimit\s+of\s+(.+?)\s+at\s+(?:x\s*=\s*)?(-?\d+(?:\.\d+)?)\s*[?.!]*$",
        lower,
    )
    if limit:
        from .real_analysis import limit_text

        return _answer(limit_text(limit.group(1).strip(), float(limit.group(2))), "real analysis")

    # Riemann sums name their rectangle count or accept the faculty's
    # default; both bounds must be explicit.
    riemann = re.search(
        r"\briemann\s+(?:sum\s+)?of\s+(.+?)\s+from\s+(-?\d+(?:\.\d+)?)\s+to\s+"
        r"(-?\d+(?:\.\d+)?)(?:\s+with\s+(\d+)\s+(?:terms?|rectangles?))?",
        lower,
    )
    if riemann:
        n = int(riemann.group(4)) if riemann.group(4) else 1000
        return _answer(
            faculty.riemann_sum(
                riemann.group(1), float(riemann.group(2)), float(riemann.group(3)), n
            ),
            "real analysis",
        )

    # A root inside a sign-changing bracket is bisection's honest claim.
    bracket_root = re.search(
        r"\b(?:root|zero)\s+of\s+(.+?)\s+(?:between|on)\s+(-?\d+(?:\.\d+)?)\s+"
        r"(?:and|to)\s+(-?\d+(?:\.\d+)?)",
        lower,
    )
    if bracket_root:
        return _answer(
            faculty.find_root(
                bracket_root.group(1),
                float(bracket_root.group(2)),
                float(bracket_root.group(3)),
            ),
            "real analysis",
        )

    # Complex analysis: description, integer powers, and roots of unity.
    if (
        "complex" in lower
        or re.search(r"\b(roots? of unity|polar form|argument of)\b", lower)
        or re.search(
            r"(?<![\w.])-?\d+(?:\.\d+)?\s*[+-]\s*\d+(?:\.\d+)?[ij]\b",
            lower,
        )
    ):
        # A winding path is an explicit list of complex vertices; the
        # center defaults to the origin unless "around z" says otherwise.
        if "winding" in lower:
            path_lit = _literal_after(text)
            if path_lit is None:
                return ParietalAnswer(
                    "complex analysis",
                    "A path literal such as [1+1j, -1+1j, -1-1j, 1-1j] is required.",
                    success=False,
                )
            try:
                path = ast.literal_eval(path_lit[0])
            except (SyntaxError, ValueError) as error:
                return ParietalAnswer("complex analysis", str(error), success=False)
            if not isinstance(path, (list, tuple)) or len(path) < 3:
                return ParietalAnswer(
                    "complex analysis",
                    "The path must list at least 3 complex points.",
                    success=False,
                )
            center: complex = 0j
            around = re.search(
                r"\baround\s+([+-]?\d+(?:\.\d+)?(?:\s*[+-]\s*\d+(?:\.\d+)?i)?)", lower
            )
            if around:
                center = complex(around.group(1).replace(" ", ""))
            return _answer(faculty.winding_number(list(path), center), "complex analysis")

        root_match = re.search(
            r"\b(\d+)(?:st|nd|rd|th)\s+roots?\s+of\s+(.+?)[?.!]*$",
            lower,
        )
        if root_match and "unity" not in lower:
            return _answer(
                faculty.complex_roots(root_match.group(2), int(root_match.group(1))),
                "complex analysis",
            )
        named_root = re.search(
            r"\b(square|cube|fourth)\s+roots?\s+of\s+(.+?)[?.!]*$",
            lower,
        )
        if named_root:
            degree = {"square": 2, "cube": 3, "fourth": 4}[named_root.group(1)]
            return _answer(faculty.complex_roots(named_root.group(2), degree), "complex analysis")

        unity = re.search(r"\b(\d+)\s*(?:th|st|nd|rd)?\s+roots? of unity", lower)
        if unity:
            return _answer(faculty.roots_of_unity(int(unity.group(1))), "complex analysis")
        power = re.search(r"([+-]?\d+(?:\.\d+)?\s*[+-]\s*\d+(?:\.\d+)?[ij])\s*\^\s*(-?\d+)", lower)
        if power:
            return _answer(
                faculty.complex_power(power.group(1).replace("j", "i"), int(power.group(2))),
                "complex analysis",
            )
        complex_expr = re.search(r"([+-]?\d+(?:\.\d+)?\s*[+-]\s*\d+(?:\.\d+)?[ij])", lower)
        if complex_expr:
            return _answer(
                faculty.complex_describe(complex_expr.group(1).replace("j", "i")),
                "complex analysis",
            )
        return ParietalAnswer(
            "complex analysis",
            "A supported complex-number expression is required.",
            success=False,
        )

    # Modular arithmetic is distinct from polynomial equation solving.
    congruence = re.search(
        r"\bsolve\s+(-?\d+)\s*x\s*[≡=]\s*(-?\d+)\s*"
        r"\(\s*mod(?:ulo)?\s+(-?\d+)\s*\)",
        lower,
    )
    if congruence:
        a, b, m = (int(value) for value in congruence.groups())
        return _answer(faculty.solve_congruence(a, b, m), "number theory")
    if re.search(r"\b(totient|euler.?s phi)\b", lower):
        from .number_theory import totient

        values = _integer_values(lower)
        if not values:
            return ParietalAnswer(
                "number theory", "An integer operand is required for totient.", success=False
            )
        n = values[-1]
        if n < 1:
            return ParietalAnswer(
                "number theory", "Totient is defined here for positive integers.", success=False
            )
        totient_value = totient(n)
        return ParietalAnswer(
            "number theory",
            f"φ({n}) = {totient_value}",
            [f"φ({n}) = {totient_value}"],
        )
    if "chinese remainder" in lower or re.search(r"\bcrt\b", lower):
        literal = _literal_after(text)
        if literal is None:
            return ParietalAnswer(
                "number theory",
                "Provide congruence pairs as [(residue, modulus), ...].",
                success=False,
            )
        try:
            pairs = ast.literal_eval(literal[0])
            if not isinstance(pairs, (list, tuple)) or not pairs:
                raise ValueError("at least one congruence pair is required")
            if any(
                not isinstance(pair, (list, tuple))
                or len(pair) != 2
                or any(not isinstance(value, int) or isinstance(value, bool) for value in pair)
                for pair in pairs
            ):
                raise ValueError("each congruence must be an integer (residue, modulus) pair")
        except (SyntaxError, ValueError) as error:
            return ParietalAnswer("number theory", str(error), success=False)
        return _answer(faculty.chinese_remainder([tuple(pair) for pair in pairs]), "number theory")

    # Number theory: integer operands are explicit and validated by the faculty.
    if re.search(
        r"\b(prime|primality|factor|factorization|prime factor|gcd|greatest common divisor)\b",
        lower,
    ):
        values = _integer_values(lower)
        if "gcd" in lower or "greatest common divisor" in lower:
            if len(values) < 2:
                return ParietalAnswer(
                    "number theory", "Two integer operands are required for gcd.", success=False
                )
            return _answer(faculty.gcd(values[-2], values[-1]), "number theory")
        if not values:
            return ParietalAnswer("number theory", "An integer operand is required.", success=False)
        if "factor" in lower:
            return _answer(faculty.factor_number(values[-1]), "number theory")
        return _answer(faculty.is_prime(values[-1]), "number theory")

    # Point-in-polygon uses two explicit coordinate literals: one point,
    # followed by the polygon vertices.
    if re.search(r"\b(inside|outside)\b", lower) and "polygon" in lower:
        point = _literal_after(text)
        polygon = _literal_after(text, point[1]) if point else None
        if point is None or polygon is None:
            return ParietalAnswer(
                "geometry",
                "Provide a point literal followed by at least three polygon vertices.",
                success=False,
            )
        return _answer(faculty.point_inside(point[0], polygon[0]), "geometry")

    # Euclidean geometry: the faculty validates point counts and computes.
    if re.search(r"\b(distance|polygon area|area of|convex hull)\b", lower):
        from .geometry import area_text, distance_text, hull_text

        if "distance" in lower:
            return _answer(distance_text(text), "geometry")
        if "hull" in lower:
            return _answer(hull_text(text), "geometry")
        return _answer(area_text(text), "geometry")

    # Graph connectivity consumes explicit edge pairs; omitted vertices are
    # not inferred from the surrounding prose.
    if "graph" in lower and re.search(r"\b(connected|connectivity)\b", lower):
        literal = _literal_after(text)
        if literal is None:
            return ParietalAnswer(
                "discrete mathematics",
                "An explicit edge-pair literal is required.",
                success=False,
            )
        return _answer(faculty.graph_connected(literal[0]), "discrete mathematics")

    # Discrete structures: relation properties over an explicit set of pairs.
    if re.search(r"\b(relation|reflexive|symmetric|antisymmetric|transitive)\b", lower):
        literal = _literal_after(text)
        if literal is None:
            return ParietalAnswer(
                "discrete mathematics",
                "A relation literal such as {(1, 1), (1, 2)} is required.",
                success=False,
            )
        return _answer(faculty.relation_properties(literal[0]), "discrete mathematics")

    if re.search(r"\bstirling(?: number)?\b", lower):
        from .combinatorics import stirling2

        values = _integer_values(lower)
        if len(values) < 2:
            return ParietalAnswer(
                "combinatorics", "Two integers n and k are required for S(n, k).", success=False
            )
        n, k = values[-2:]
        if n < 0 or k < 0 or k > n:
            return ParietalAnswer(
                "combinatorics", "Require integers with 0 ≤ k ≤ n.", success=False
            )
        stirling_value = stirling2(n, k)
        return ParietalAnswer("combinatorics", f"S({n}, {k}) = {stirling_value}")
    if "stars and bars" in lower:
        from .combinatorics import stars_bars

        values = _integer_values(lower)
        if len(values) < 2:
            return ParietalAnswer(
                "combinatorics",
                "Specify the number of identical objects and the number of bins.",
                success=False,
            )
        objects, bins = values[-2:]
        if objects < 0 or bins < 1:
            return ParietalAnswer(
                "combinatorics", "Require objects ≥ 0 and bins ≥ 1.", success=False
            )
        stars_bars_value = stars_bars(objects, bins)
        return ParietalAnswer(
            "combinatorics",
            f"C({objects + bins - 1}, {bins - 1}) = {stars_bars_value}",
        )

    # Combinatorics: choose/arrange/derange are unambiguous operation names.
    if re.search(
        r"\b(choose|combination|combinations|arrange|permutation|derangement|multinomial)\b",
        lower,
    ):
        from .combinatorics import arrange_text, choose_text, derange_text

        if "multinomial" in lower:
            literal = _literal_after(text)
            counts: list[int] | None = None
            if literal is not None:
                try:
                    value = ast.literal_eval(literal[0])
                    if isinstance(value, (list, tuple)) and all(
                        isinstance(item, int) and not isinstance(item, bool) for item in value
                    ):
                        counts = list(value)
                except (SyntaxError, ValueError):
                    counts = None
            if counts is None:
                counts = _integer_values(lower)
            if not counts:
                return ParietalAnswer(
                    "combinatorics",
                    "Group sizes are required, as a list or a run of integers.",
                    success=False,
                )
            return _answer(faculty.multinomial(counts), "combinatorics")

        choose = re.search(r"\bchoose\s+(-?\d+)\s+(?:from|of)\s+(-?\d+)", lower)
        if choose:
            k, n = map(int, choose.groups())
            return _answer(choose_text(n, k), "combinatorics")
        arrange = re.search(r"\barrange\s+(?:(-?\d+)\s+of\s+)?(-?\d+)", lower)
        if arrange:
            k_text, n_text = arrange.groups()
            return _answer(
                arrange_text(int(n_text), int(k_text) if k_text else None), "combinatorics"
            )
        derange = re.search(r"\bderangements?\s+of\s+(-?\d+)", lower)
        if derange:
            return _answer(derange_text(int(derange.group(1))), "combinatorics")
        return ParietalAnswer(
            "combinatorics",
            "State a supported choose, arrange, or derangement operation.",
            success=False,
        )

    # Finite topological spaces are represented by their open-set family.
    finite_topology = re.search(r"\btopology on (\d+) points?\b", lower)
    if finite_topology and "interior" in lower:
        # Natural phrasing names the subset first ("interior of {1}
        # ..."), then the open-set family.
        subset_lit = _literal_after(text)
        opens_lit = _literal_after(text, subset_lit[1]) if subset_lit else None
        if opens_lit is None or subset_lit is None:
            return ParietalAnswer(
                "topology",
                "A subset literal followed by an open-set family is required.",
                success=False,
            )
        try:
            subset = ast.literal_eval(subset_lit[0])
            opens = ast.literal_eval(opens_lit[0])
        except (SyntaxError, ValueError) as error:
            return ParietalAnswer("topology", str(error), success=False)
        return _answer(
            faculty.topological_interior(int(finite_topology.group(1)), opens, subset),
            "topology",
        )
    if finite_topology:
        literal = _literal_after(text)
        if literal is None:
            return ParietalAnswer(
                "topology", "An explicit family of open sets is required.", success=False
            )
        try:
            opens = ast.literal_eval(literal[0])
        except (SyntaxError, ValueError) as error:
            return ParietalAnswer("topology", str(error), success=False)
        return _answer(faculty.is_topology(int(finite_topology.group(1)), opens), "topology")

    # The propositional faculty consumes its documented structured tuple
    # representation; this is not a natural-language formula parser.
    if "tautology" in lower or "satisfiable" in lower:
        literal = _literal_after(text)
        if literal is None:
            return ParietalAnswer(
                "propositional proof", "A structured proposition tuple is required.", success=False
            )
        try:
            proposition = ast.literal_eval(literal[0])
        except (SyntaxError, ValueError) as error:
            return ParietalAnswer("propositional proof", str(error), success=False)
        if not isinstance(proposition, tuple):
            return ParietalAnswer(
                "propositional proof", "The proposition must be a tuple.", success=False
            )
        if "tautology" in lower:
            return _answer(faculty.is_tautology(proposition, words=text), "propositional proof")
        return _answer(faculty.is_satisfiable(proposition, words=text), "propositional proof")

    # Derivability asks for two literals: the premise list, then the
    # goal tuple — chained modus ponens and modus tollens do the rest.
    if re.search(r"\b(?:deduce|derive|infer)\b", lower):
        premises_lit = _literal_after(text)
        goal_lit = _literal_after(text, premises_lit[1]) if premises_lit else None
        if premises_lit is None or goal_lit is None:
            return None
        try:
            premises = ast.literal_eval(premises_lit[0])
            goal = ast.literal_eval(goal_lit[0])
        except (SyntaxError, ValueError) as error:
            return ParietalAnswer("propositional proof", str(error), success=False)
        if not isinstance(premises, (list, tuple)) or not isinstance(goal, tuple):
            return ParietalAnswer(
                "propositional proof",
                "Premises must be a list of proposition tuples; the goal a tuple.",
                success=False,
            )
        return _answer(faculty.deduce(list(premises), goal), "propositional proof")

    # Topology's Euler characteristic is directly expressible as V, E, F.
    euler = re.search(
        r"\beuler characteristic\b.*?\b(\d+)\s+vertices?\b.*?"
        r"(\d+)\s+edges?\b.*?\b(\d+)\s+faces?\b",
        lower,
    )
    if euler:
        return _answer(
            faculty.euler_characteristic(*(int(value) for value in euler.groups())),
            "topology",
        )

    # The canonical small groups can be asked for by name: the cyclic
    # table of n, or Klein's four-group.
    canonical = re.search(
        r"\b(cyclic|klein)\b[^?.!]*\btable\b|\btable\b[^?.!]*\b(cyclic|klein)\b", lower
    )
    if canonical:
        kind = "klein" if "klein" in lower else "cyclic"
        n_match = re.search(r"\bz_?(\d+)\b|\b(?:of|for|order)\s+(\d+)\b", lower)
        order = int(next(group for group in n_match.groups() if group)) if n_match else None
        return _answer(faculty.canonical_table(kind, order), "axioms")

    # Cayley-table axiom classification requires a literal square table.
    if re.search(r"\b(cayley table|classify.*structure|algebraic axioms)\b", lower):
        literal = _literal_after(text)
        if literal is None:
            return ParietalAnswer(
                "axioms", "A square Cayley-table literal is required.", success=False
            )
        try:
            table = ast.literal_eval(literal[0])
        except (SyntaxError, ValueError) as error:
            return ParietalAnswer("axioms", str(error), success=False)
        return _answer(faculty.classify_structure(table), "axioms")

    return None
