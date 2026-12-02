# Evidence availability

The Git checkout contains the recorded scientific reports, available configuration records and committed metrics. It does not contain every raw trajectory, timing sample, checkpoint or external ZIP. An artifact index is a reference to evidence, not a copy of that evidence.

| Study | Availability |
|---|---|
| Independent held-out | [Actions artifact index](../independent_heldout/artifact_index.json), 20 completed cells and smoke |
| AWN comparison | [Actions artifact index](../awn_comparison/artifact_index.json), development, locks and confirmation |
| Inference | [Actions artifact index](../inference/artifact_index.json), five paired blocks and smoke |
| Numerical validation | [Actions artifact index](artifact_index.json), earlier paired replay and smoke |
| Complexity characterization | [Committed reports and configuration manifests](../complexity_characterization/); full external raw checkpoint and audited CSV archive not available in this checkout |
| Other experiments | Consult the individual results and protocol; missing raw files must not be inferred from aggregate reports |

The Actions metadata above was retrieved on 2026-12-02. Listed artifacts were not expired at that check; their listed retention deadlines are 2 March 2027 (UTC). Access may require repository permissions. Durable archival of the original ZIP bytes is still required. The historical T1–T3 raw ZIPs were not available for transfer during this revision.

Preserve hashes and complete original files when depositing the external evidence in a durable data archive. Do not silently replace missing original outcomes with new runs. Recomputed results must be labeled separately.
