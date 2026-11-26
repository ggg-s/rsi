"""用同一组模拟观测，对比两版推理引擎稳定性检查。"""

from typing import NamedTuple


class Trace(NamedTuple):
    ready: bool
    output: str
    latency_ms: int


class Case(NamedTuple):
    name: str
    observed: Trace
    expected_output: str
    budget_ms: int
    known_regression: bool


# 每个观测来自一道有固定答案的合成请求。耗时是样例数据。
CASES = (
    Case("正常", Trace(True, "4", 80), "4", 100, False),
    Case("恰好达到时限", Trace(True, "4", 100), "4", 100, False),
    Case("未就绪", Trace(False, "", 0), "4", 100, True),
    Case("输出偏差", Trace(True, "5", 75), "4", 100, True),
    Case("耗时回退", Trace(True, "4", 145), "4", 100, True),
)


def check_health(trace, expected_output, budget_ms):
    return [] if trace.ready else ["服务未就绪"]


def check_response(trace, expected_output, budget_ms):
    findings = check_health(trace, expected_output, budget_ms)
    if findings:
        return findings
    if trace.output != expected_output:
        findings.append(f"实际输出 {trace.output!r}，期望 {expected_output!r}")
    if trace.latency_ms > budget_ms:
        findings.append(f"耗时 {trace.latency_ms} ms，预算 {budget_ms} ms")
    return findings


def main():
    defects = sum(case.known_regression for case in CASES)
    controls = len(CASES) - defects
    for label, check in (("v1 就绪检查", check_health), ("v2 就绪、输出与耗时检查", check_response)):
        print(f"\n{label}")
        found = false_alarms = 0
        for case in CASES:
            trace = case.observed
            findings = check(trace, case.expected_output, case.budget_ms)
            verdict = "拦截" if findings else "通过"
            print(f"  {case.name} | {verdict} | ready={trace.ready}, "
                  f"output={trace.output!r}, latency={trace.latency_ms} ms")
            for reason in findings:
                print(f"    {reason}")
            if findings and case.known_regression:
                found += 1
            elif findings:
                false_alarms += 1
        print(f"  检出 {found}/{defects}，误报 {false_alarms}/{controls}")


if __name__ == "__main__":
    main()
