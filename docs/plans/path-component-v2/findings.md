# Findings: path-component-v2

Spec: docs/specs/2026-12-29-path-component-v2.md. Plan: plan.json. Append only, under `## <task-id>`.

- Run at most two pytest processes at once; eight exhausted memory on the dev machine.
- These fail on unmodified `be0313d` on the dev machine too: six link tests in test_dicom_io.py, three in test_organize.py, one in test_parity.py.
