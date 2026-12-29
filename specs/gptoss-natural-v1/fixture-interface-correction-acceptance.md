# Native path correction decision

Decision: PASS_SOURCE_AND_INVENTED_CPU_TEST_PREPARATION_ONLY.

The independent critic's REQUEST_CHANGES report is preserved at fixture-interface-review.md, SHA256 cf4d7e42130dc30669f522b0a08bb3dd4e692fb619544a1347998309f9f6bb3a. Its finding was correct: the previous map relocated paths that native authority, RemoteGraph and controller require at the bundle root. The earlier test-preparation decision did not establish full issuance coverage or actual operation permission.

Root inspected the exact source checks in c80 authority: root/<stage>-base-A0.tar, handoff/<stage>-local-launch.json, root/<stage>-remote-A1.tar and handoff/<stage>-receipt.json. The controller selects the same root remote A1, and RemoteGraph enforces the handoff members. The corrected map preserves these paths. G1's public wrapper publication stays in root/handoff and must match the actual native final-grant bytes. Current config, data, reports and operators remain under natural-package; parent ancestry and collision checks remain intact. No native function changes are needed.

Accepted corrected hashes:

- requirements.md: d5ea7736b2925209dfbedbd661e94063472431f940e925b238e1867f530da297
- architecture.md: 3da9d6dbcd92337dd8ae09ed99196e11dcbb6225cb60d08e23a70bd1578ba7d2
- tasks.md: 37e2525b312982d1fd4fada31f19d9ebf94096ecb58a26a6dd03bae6e2f0d5e8
- fixture-interface.md: 89968fb82f02092d8aee60bf704df4a024c20abf203030d4861e1daf7d60c990

This is Root's separate resolution of the concrete critic finding, not a rewritten critic PASS. It permits independent invented CPU tests under the corrected interface. Full new-operator positive and negative tests, honest RED, implementation and independent acceptance remain required. No actual private inspection, copying, signing, runtime or training is authorized by this decision.
