# Layout cleanup — 2026-12-09

Ground-truth code was split from the monolithic `labeling.py` into schema,
metadata, pairing and target modules. Production preparation imports that package;
`labeling.py` continues to export old names, including notebook compatibility
helpers. No schema version, feature value, label rule, model weight or data path
is deliberately changed. Research scripts keep their original relative locations.

The historical experiment-specific check moved beside its experiment. The default
suite keeps useful contracts, rather than running archived research protocols.
README now points to a workflow, data contract, methodology, explanations, and
results/experiment indexes. Old report paths remain stable because scripts and
previous citations refer to them.

Review all previous uncommitted changes together with this cleanup. Run the local
suite and verify a tiny PCAP preparation/inference round trip. A preservation audit
checks existing data/checkpoint size and modification time. No large preparation,
full retraining, capture, commit, merge or push is performed during reorganization.

## Completed checks

47 default local checks passed, including tiny capture preparation and model round trips. The historical experiment check passes separately. All ground-truth function/class ASTs match the pre-cleanup working tree.

Across the three repositories, 11,314 pre-existing data/model/notebook/artifact files were checked unchanged by size and modification time. Editable installs use the existing root `.venv`. A real Warnet capture was not launched; verify one fresh run before relying on the reorganized deployment for a long campaign.
