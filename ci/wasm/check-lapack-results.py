#!/usr/bin/env python3
"""Check Meson's testlog.json for the semicolon-lapack CMocka suite.

Upstream v0.01.5-pre test mains discard CMocka's failure count and exit 0, and
the smoke tests do not enable Meson's TAP protocol, so a failing smoke test
would otherwise appear green to `meson test`. This script verifies that every
registered test ran, exited 0 with status OK, and emitted clean TAP output
matching its plan without any `not ok` or `Bail out` lines.
"""

import argparse
import json
import re
import sys

RE_PLAN = re.compile(r"^1\.\.(\d+)$")
RE_OK = re.compile(r"^ok \d+ - .+?((?: # SKIP(?: .*)?)?)$")


def parse_tap(stdout):
    """Return (planned, ok_count, skip_count, bad_blocks) for a TAP stream."""
    planned = 0
    ok_count = 0
    skip_count = 0
    bad_blocks = []
    lines = stdout.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i]
        m_plan = RE_PLAN.match(line)
        if m_plan:
            planned += int(m_plan.group(1))
        elif (
            line.startswith("not ok ")
            or line.startswith("Bail out")
            or line.startswith("# not ok")
        ):
            block = [line]
            while i + 1 < len(lines) and lines[i + 1].startswith("  "):
                i += 1
                block.append(lines[i])
            bad_blocks.append("\n".join(block))
        else:
            m_ok = RE_OK.match(line)
            if m_ok:
                ok_count += 1
                if m_ok.group(1):
                    skip_count += 1
        i += 1
    return planned, ok_count, skip_count, bad_blocks


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--testlog", required=True)
    ap.add_argument("--tests-json", required=True)
    args = ap.parse_args()

    with open(args.tests_json, encoding="utf-8") as fh:
        expected = [t["name"] for t in json.load(fh)]
    if not expected:
        sys.exit("check-lapack-results.py: registered test inventory is empty")

    seen = set()
    failures = []
    total_ok = 0
    total_skip = 0

    with open(args.testlog, encoding="utf-8") as fh:
        for raw in fh:
            raw = raw.strip()
            if not raw:
                continue
            rec = json.loads(raw)
            # Meson < 1.10 writes "proj:suite / test"; >= 1.10 writes "suite - proj:test".
            name = rec["name"].rsplit(" / ", 1)[-1].rsplit(":", 1)[-1]
            seen.add(name)

            if rec.get("result") != "OK" or rec.get("returncode") != 0:
                failures.append(
                    f"{name}: result={rec.get('result')!r}, rc={rec.get('returncode')}"
                )
                continue

            planned, ok_count, skip_count, bad_blocks = parse_tap(rec.get("stdout") or "")
            total_skip += skip_count
            total_ok += ok_count - skip_count

            if bad_blocks:
                detail = bad_blocks[0]
                stderr = (rec.get("stderr") or "").strip()
                if stderr:
                    detail += "\n" + "\n".join(stderr.splitlines()[:10])
                failures.append(f"{name}: {len(bad_blocks)} failing TAP line(s)\n{detail}")
            elif planned == 0 or ok_count != planned:
                failures.append(
                    f"{name}: expected {planned} TAP results from plan, saw {ok_count}"
                )

    missing = sorted(set(expected) - seen)
    if missing:
        failures.append(
            f"{len(missing)} registered test(s) missing from testlog: "
            f"{', '.join(missing[:5])}"
        )

    if failures:
        for msg in failures[:20]:
            print(f"check-lapack-results.py: FAIL: {msg}", file=sys.stderr)
        sys.exit(f"check-lapack-results.py: {len(failures)} failure(s)")

    print(
        f"check-lapack-results.py: {len(seen)}/{len(expected)} tests passed "
        f"({total_ok} subtests ok, {total_skip} skipped)"
    )


if __name__ == "__main__":
    main()
