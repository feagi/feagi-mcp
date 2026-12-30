# Saving, loading, and merging genomes

## Contents

- What is saved where
- Snapshots (rollback points)
- Saving and exporting
- Loading and replacing
- Merging a genome into the running brain (amalgamation)

## What is saved where

| Artifact | Holds | Tools |
|---|---|---|
| Genome | Blueprint: regions, areas, parameters, mapping rules, morphologies, modulators | `save_genome_to_filesystem()`, `download_genome()`, `save_brain_snapshot()` |
| Region genome | One region subtree as a standalone genome | `download_region_genome(region_id)` |
| Connectome | The grown network, including learned weights | `download_connectome()`, `upload_connectome(file_path)` |

Tool edits change the running brain immediately. Nothing reaches disk until you save. A
genome save or snapshot does **not** keep learned weights or membrane potentials; save the
connectome when learning matters.

## Snapshots (rollback points)

Take a snapshot before any change that is hard to undo: replacing the genome, deleting areas
or mappings, or replacing mapping rules.

- In Studio (always preferred): `save_brain_snapshot(label, note?)` (a Studio tool; if it is not listed, call it through `call_studio_tool`) pins a named snapshot of the
  experiment, genome and connectome. The genome goes to the experiment in Composer (team-aware,
  same revision rules as autosave); the full connectome stays on this machine and its lite form
  uploads asynchronously, so check `list_brain_snapshots()` `sync` before relying on it
  elsewhere. Labels may contain spaces: normalized to NFC, trimmed, internal whitespace collapsed to
  single spaces, 1-128 characters; Unicode letters, digits, spaces and printable punctuation are
  allowed, control characters, `/` and `\` are not. Unique per experiment (team-wide for team experiments), case-sensitive, after normalization.
- `list_brain_snapshots()` lists them; `restore_brain_snapshot(label)` reverts the genome and
  reloads the connectome. Confirm first; for a team experiment it changes the shared brain and
  notifies the team.
- Cite labels in notebook entries as `refs.snapshots` (e.g. before a risky `change`).
- Standalone without Studio (dev-only, local files, not synced or shared):
  `snapshot_genome(label, description)`, `list_genome_snapshots()`, `restore_genome_snapshot(label)`,
  `delete_genome_snapshot(label)`; `overwrite=True` replaces a label. With Studio present these
  return `use_studio_snapshot` naming the Studio tool to call. FEAGI rebuilds runtime state on
  a genome-only restore, so learned weights are lost.

## Saving and exporting

- `save_genome_to_filesystem(file_path, genome_title)` saves the running genome the same way
  Brain Visualizer does. Without `file_path`, FEAGI uses its genome directory.
- `download_genome()` writes the genome to a `.genome` file and returns its path: FEAGI's own
  file format can't be read here. A FEAGI that sends JSON gets the whole document back inline.
- `download_region_genome(region_id)` exports one circuit as a self-contained genome (only the morphologies its mappings reference, plus those of mappings entering it from outside; `prune_morphologies=False` returns FEAGI's full list; `file_path=...` writes the export to disk and returns the path, byte count and an area/morphology/region summary instead of ~25 KB inline, ready for `validate_genome(file_path=...)`). Mappings that ENTER the region from outside live in their source areas and are cut by the export; the result lists them (`entering_mappings`, or `export_notes.entering_mappings` inline) with morphology, PSC, delay and plastic flag. Re-create them when the region is merged (e.g. a pattern former's `pf_phase_*` rules from a CPG in another region)
  (mappings leaving the region are dropped), ready to share or merge elsewhere.
- `download_connectome()` saves the connectome to disk and returns its `file_path`.

## Loading and replacing

All of these replace the running brain. Snapshot and confirm first.

- `load_genome_from_file(path)` loads a `.genome` file read by the MCP server. Prefer it to
  `upload_genome()` for files on disk: only the path crosses into the conversation.
- `upload_genome(genome_json)` uploads a genome document you have in hand. Check it first
  with `validate_genome(genome_json)` or `validate_genome(file_path=...)`.
- `load_barebones_genome()` resets to a minimal genome with only core areas, as a clean start.
- `upload_connectome(file_path)` restores a saved connectome, including learned weights.

## Merging a genome into the running brain (amalgamation)

Amalgamation adds another genome (for example a circuit from Brain Hub or a region export)
into the running brain without replacing it.

Brain Hub genomes: merge them with Studio's `augment_genome_from_hub` (or
`replace_genome_from_hub` to replace the brain). These register the download and the
ancestry, including the exact release. `queue_amalgamation_by_payload` is for local files and
region exports only. It records no Hub download and no lineage.

1. `queue_amalgamation_by_payload(genome_json)` with the full genome document as a JSON
   string. It returns an `amalgamation_id`. Pass `fit_plan` to create areas at sizes fitted to the robot.
2. `health_check()` shows `amalgamation_pending` and `brain_regions_root`.
3. `confirm_amalgamation_destination(amalgamation_id, circuit_origin_x, circuit_origin_y,
   circuit_origin_z, brain_region_id)` places it, usually under the root region. The result
   lists `skipped_existing_areas`: areas that already existed (such as shared standard I/O),
   which is expected.
4. Inspect the new region with `get_region_circuit()` and wire it into the rest of the brain.

In Neurorobotics Studio, users can also merge Brain Hub genomes from the desktop app (same registration).
Publishing a block back to Brain Hub, with its datasheet, is described in [hub-block-datasheet.md](hub-block-datasheet.md); the user does the final publish in Studio.
