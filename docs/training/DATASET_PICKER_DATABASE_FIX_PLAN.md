# Dataset Map Picker Database Fix — Implementation Plan

## Current handoff status

**Parts 3a and 6a are complete and frozen.** Part 3a's latest reported verification passed 145/145 tests across `dataset_picker_model_qt`, `training_library`, `dataset_picker_qt`, `client_catalog`, `dataset_selection`, and `dataset_selection_jobs`. Earlier reports also recorded 168 passing tests plus 61 subtests and an independent 43/43 model-and-picker run. The malformed-GUID grouping case passes; the earlier failure did not reproduce and its cause is unconfirmed. Part 3a's contract also makes an explicitly present `total_objects` authoritative (including unknown values) and uses per-map identity rather than online set ID when a Lazer set GUID is invalid/missing.

**Part 6b is complete** (session `sess_da1a4152-e4a4-42fa-9e68-0c622b7c0ec9`, continuation of the Part 6a owner). `desktop/dataset_picker.py` now hosts a `QTreeView` over `DatasetPickerModel` + `MembershipFilterProxy`: normalization and `prepare_picker_data` run in the scan worker and install with one reset (preserving surviving selections), search text/collection changes begin a proxy query immediately and launch `match_picker_data` on a worker after a 150 ms debounce with stale workers cancelled and stale completions rejected, visible-only bulk actions flush the pending query synchronously first, mapsets start collapsed with Expand all/Collapse all controls and auto-exposure of matching difficulties while filtering, and checked keys/votes/overrides live in model state (`set_votes`, `set_tag_dictionary`, `metadata_overrides()`) with the `picker_result()` contract unchanged. One addition to the Part 6a file: public `MembershipFilterProxy.reset_filter()` (also covered by a new model test). Evidence: focused model+picker **46 passed** (`14.9s`); combined regression including `training_library`, `client_catalog`, `dataset_selection`, `dataset_selection_jobs`, `training_datasets` — **218 passed** (`74.5s`); `training_qt` **29 passed** (`33.2s`); all `QT_QPA_PLATFORM=offscreen`. Behavior changes: duplicate-MD5 selection keys the first prepared row (was last tree item) and the unfiltered view starts collapsed per the agreed requirement. No Realm access, no commits or pushes; all remaining parts stay gated on Part 1.

**Update (2026-11-30 — Offline exclusive-read snapshot + compiled `LazerReader` helper implemented):** Because Realm .NET 20.1.0 either mutates `T-DB` `top_ref` on writable opens or crashes in `Immutable` mode under concurrent writes, the project adopted **offline-only native lazer access**: `desktop/lazer_reader.py` acquires `CreateFileW(..., GENERIC_READ, FILE_SHARE_READ)` on `client.realm` and `client.realm.lock` (failing fast with `WinError 32` if osu!lazer is open, zero bytes mutated and zero sidecars created in the lazer folder), streams a private temp `snapshot.realm`, and invokes the compiled self-contained `win-x64` C# helper (`tools/lazer_reader/dist/win-x64/LazerReader.exe`, bundling `Realm 20.1.0`, untrimmed) with `IsReadOnly = true`. Integrated zero-blob `scan_lazer_library`, MD5-indexed `_stage_lazer` with `alternate_provenance` fallback, application-lifetime `CatalogCache` + picker `Refresh`, removed legacy PowerShell `_LAZER_READER` code, and migrated native Realm tests to `LazerReader.exe write-fixture`.

**Part 1 is NO-GO for the tested Realm 20.1.0 managed package / Realm Core 20.1.2 configurations.** Per the recorded go/no-go report, writable default/typed opens changed synthetic `.realm` bytes, and readonly-typed access crashed in Realm Core during concurrent writer activity. Missing-file, corruption, schema-callback and sidecar observations are documented there; replacement/runtime-mismatch coverage remains incomplete. No live osu!lazer database was opened. Parts 2, 3b and 4 remain gated; reopen the gate only after proving a newly supported snapshot/read configuration. Do not begin reader/import/cache integration or claim the five-second target before then.

**Fix progress (2026-11-30):** Finding 1, unsafe native Realm access reachable, is mitigated by failing closed at the shared manifest-reader boundary. The public preview/import paths raise `LazerInstallError`, catalog browsing raises `LibraryError`, and all identify the blocked safety proof. Updated user-facing docs; legacy native-reader integration tests are explicitly skipped until a safe reader exists. Regression coverage: `test_lazer_database_access_fails_closed_at_public_entry_points` plus `test_lazer_catalog_scan_is_disabled_until_safe_reader_passes`. Verification: `tests.test_training_datasets`, `tests.test_client_catalog`, and `tests.test_training_library` — **121 tests passed, 8 native Realm tests skipped**. This is a safety mitigation, not completion of the Realm feature or Part 1 proof.

**Next fix:** direct `LocalBeatmap(...)` construction with a complete object breakdown must derive `total_objects` while explicit `None` remains authoritative.

**Fix progress (2026-11-30 — finding 2 mitigated):** Added public dialog regressions before implementation at the agreed `DatasetPickerDialog` seam. `test_result_stays_bound_to_scanned_source_when_controls_change` first reproduced the defect: after scanning `C:/lib`, changing the editable path/kind left Import enabled and made `picker_result()` report the edited controls instead of the catalog source. `test_rescanning_different_root_does_not_transfer_selection_state` covers a selected map plus a tag override in `C:/one`, followed by a scan of `C:/two`; the new catalog must start with no selected checks or metadata patches. The implementation captures `(source_type, source_path)` when a scan starts and records it only after a successful install. Source-control edits now invalidate import eligibility until the controls match that captured source, and the import handler repeats the guard. `picker_result()` reports the captured source/provenance rather than editable controls, including the captured kind's lazer path policy. Model state is preserved only when the completed scan's captured source exactly equals the previously installed source; scans of another root install with `preserve_state=False`, clearing checks, overrides, and votes. Same-source refreshes retain surviving state through the existing model pruning contract. Existing lazer result coverage was moved to a genuinely lazer-bound dialog rather than changing the kind after a stable scan. Verification: the non-gated picker/model/training Qt process ran **77 tests, all passing** (`40.026s`, offscreen); the focused picker file ran **37 tests, all passing** (`16.122s`). The broader command including `tests.test_dataset_selection` remains blocked by the earlier safety gate: **10 failures/errors** are legacy lazer manifest fixtures now stopped by `_read_lazer_manifest()` as designed. No Realm access, commits, or pushes. Next: address malformed/invalid set GUID fallback grouping without weakening the source-bound state rules.

**Fix progress (2026-11-30 — finding 3 mitigated):** Added malformed non-empty set-GUID coverage at both agreed library and picker seams. The new `CatalogContractTests.test_mapset_identity_falls_back_per_map_without_a_valid_group_identity` first failed because two lazer rows sharing `not-a-valid-realm-guid` were grouped as `("lazer", root, invalid_text)`. The dialog regression `test_realm_records_with_malformed_guid_do_not_group` verifies that the same malformed GUID cannot collapse two difficulties into one mapset or one summary count. Implemented `_valid_guid()` in `desktop/training_library.py`; it returns a canonical UUID only when Python's UUID parser accepts the value. `mapset_identity()` now uses that strict helper for lazer set grouping, while `_canonical_guid()` remains unchanged for provenance round-trips so malformed source data is not silently rewritten. When the set GUID is absent or invalid, the existing per-map locator fallback uses beatmap GUID, path, MD5, filename, or folder rather than online `set_id`. One model fixture used placeholders (`set-a`/`set-b`) that were intentionally treated as group identifiers; those fixtures now use valid UUID literals so they continue testing valid GUID grouping under the stricter contract. Verification: focused `tests.test_training_library tests.test_dataset_picker_model_qt tests.test_dataset_picker_qt tests.test_client_catalog` — **99 passed** (`17.786s`); picker/model/training Qt coverage — **78 passed** (`42.780s`), all offscreen. No Realm access, commits, or pushes. Next: derive totals for direct `LocalBeatmap` construction without overriding explicit unknown totals.

Synthetic 50k-difficulty / 10k-set timings reported for Part 6a: prepare 1.0479 s; model/proxy construction 0.0025 s; search 0.9563 s; publish/count 0.0102 s. These are component timings only, not the live-library acceptance result. No commits or pushes were made.

## Context and goal

The current lazer picker copies `client.realm`, launches a PowerShell reader that exports file mappings, then reads, hashes and parses every `.osu` blob to construct picker metadata. Afterward it eagerly allocates a widget for every mapset and difficulty. BeatmapExplorer instead accesses stored Realm metadata and displays lightweight virtualized rows.

Replace lazer browsing with a Realm-backed metadata catalog and complete the shared picker model integration. The performance acceptance target is a full, searchable and selectable supported catalog within **five seconds** on the current library, measured from Scan in a fresh app process with ordinary OS caching. Report cold-disk timing separately.

## Agreed requirements

- Support lazer database catalogs first; defer an osu!stable database reader. Shared picker UI changes apply to existing sources.
- Lazer may stay open and write while the picker scans. Each scan presents one consistent committed version; changes appear on explicit Refresh or the changed-database check when reopening. Do not implement continuous synchronization.
- Browsing trusts stored database metadata and opens no beatmap or audio blobs. Dataset import verifies selected beatmaps and their referenced audio.
- Deliver a compiled, self-contained Windows x64 .NET helper with checked-in source and reproducible publish instructions. Users should not need PowerShell or a .NET SDK/runtime to read their installed lazer database.
- Reuse immutable catalog metadata in application memory across dialog openings; provide explicit Refresh. Do not introduce a persistent disk catalog cache.
- Catalog visible difficulties in built-in rulesets 0–3. Report hidden, pending-deletion, custom/unsupported ruleset and malformed-record exclusions.
- Normalize MD5 as the selection identity; deduplicate identical local MD5s deterministically while retaining provenance. Group lazer sets by Realm GUID.
- Start with collapsed mapsets; include Expand all/Collapse all and expose matching difficulties during search.
- Normal Realm lock/management sidecar access is permitted. Commits, migrations, compaction, destructive resets, and creation of a missing source database are forbidden.
- Preserve existing stable/prepared import paths, lazer checksum-based handoff, collection behavior, community vote behavior and manual tag override semantics.

## 1. Blocking gate: prove a safe concurrent Realm reader

This is the first implementation milestone. Do not integrate an unproven Realm opening strategy or fall back to copying a live `client.realm` with ordinary filesystem reads.

The local reference is osu!lazer 2026.1117.0, Realm 20.1.0, schema 52. The installed Realm API documents `Refresh()` and `Freeze()`. `Freeze()` gives an immutable view of one database version, but it does not prove the initial open is safe alongside lazer's writer. Do not infer concurrent-writer support from `IsReadOnly = true`; its reported native mapping is immutable mode and its concurrent-use guarantees remain unproven.

Build a minimal reader and a separate synthetic writer in an isolated test directory, using the matching trusted managed/native Realm libraries. Prove that a supported configuration:

1. Opens an existing compatible database while another process commits writes.
2. Allows writer progress and does not commit, migrate, compact, reset, or create the database on reader open/dispose.
3. Refreshes and freezes a consistent committed version; all catalog, collection and related mapping projections come from that same frozen version.
4. Releases frozen/live handles promptly.
5. Fails safely for missing/replaced databases, unsupported schema/file format, corruption and runtime mismatch.

The candidate sequence is a coordinated dynamic Realm open on a dedicated helper thread, `Refresh()`, `Freeze()`, DTO materialization and prompt disposal. The exact open configuration is conditional on this proof. API/source evidence and isolated synthetic tests must establish guards against migration and accidental creation: `ShouldDeleteIfMigrationNeeded = false`, a throwing migration callback or a pre-open `File.Exists` check alone is insufficient.

Prefer direct frozen reads. If a standalone snapshot is necessary, prove a Realm-supported copy operation such as `WriteCopy()` for the chosen source mode. Never copy a live Realm file using Python chunk reads while lazer is writing.

If the supported public API cannot satisfy the no-commit/open-existing requirements, report the blocker precisely. Do not weaken the requirements or silently require lazer to close. Independent model/UI work may continue, but the database feature cannot be called complete.

References: `D:/Code/BeatmapExporter/BeatmapExporterCore/Exporters/Lazer/LazerDB/LazerDatabase.cs:64`; matching ppy source in `D:/Code/osu-build-reference-2026.1117.0`; installed Realm XML at `C:/Users/lamff/.nuget/packages/realm/20.1.0/lib/net8.0/Realm.xml`.

## 2. Compiled reader and Python boundary

Create a small helper project under `tools/lazer_reader/` and a PyQt-free adapter at `desktop/lazer_reader.py`.

- Publish a self-contained `win-x64` executable and dependencies to a documented application artifact directory. Disable trimming because Realm dynamic schema access relies on runtime metadata.
- Include source, pinned build requirements, a reproducible local publish script, helper discovery and actionable missing-helper errors. Do not publish or download anything during implementation unless separately requested.
- Reuse trusted runtime discovery from `_lazer_runtime()` in `desktop/training_datasets.py:548`, separating Realm assembly discovery from the current PowerShell requirement. Load only the installed lazer app runtime or explicit `MAPPERATORINATOR_LAZER_REALM_DIR`; never load assemblies from the selected beatmap/data directory.
- Resolve matching managed/native Realm dependencies (including `realm-wrappers.dll`) deliberately. Fail clearly on unsupported versions/architectures; do not mix arbitrary runtime assemblies.
- Provide versioned `catalog` and `manifest` projections. Perform Realm enumeration, linking, indexing and JSON serialization in managed C# using `System.Text.Json`; do not loop through Realm records in PowerShell or use `ConvertTo-Json`.
- Build a SHA-256-to-logical-filename index once per set rather than linearly searching file mappings for each difficulty.
- Emit plain DTOs, collection hashes, exclusions/skips, protocol/capability version and phase timings. Never serialize live Realm objects.
- Materialize each invocation's required projections from one frozen version. Browsing and later import are separate reads by design.
- Write to a private temporary response file and publish it only after complete success. Validate the response envelope in Python, clean temporary artifacts on success/failure/cancel, and avoid routing a large catalog through captured console output.
- Reuse subprocess timeout, cancellation polling, kill/reap and cleanup patterns in `_read_lazer_manifest()` at `desktop/training_datasets.py:568`. Translate cancellation to `ScanCancelled` for browsing while retaining `ImportCancelled` for import callers. Surface actionable concise errors rather than native stack traces.
- Keep the helper short-lived unless profiling later demonstrates that process startup prevents the agreed target.

## 3. Catalog schema and lazer projection

Extend `LocalBeatmap` and `LibraryCatalog` in `desktop/training_library.py:95` while keeping existing dictionary callers and stable records compatible. Add explicit source and mapset provenance, Realm set/beatmap GUIDs, stored SHA-256, nullable total object count and nullable fields for data Realm does not persist.

| Picker value | Lazer projection |
|---|---|
| Selection checksum | `Beatmap.MD5Hash`, normalized lowercase; never substitute `OnlineMD5Hash` |
| Blob identity | `Beatmap.Hash`; construct its path without opening/statting each blob |
| Mapset identity | Owning `BeatmapSet.ID` GUID |
| Online map/set IDs | Stored `OnlineID`; retain unknown/null values |
| Difficulty name | `DifficultyName` |
| Title/artist/source/mapper tags | Per-difficulty `Metadata`, not arbitrary set metadata |
| Creator | `Metadata.Author.Username` |
| Ruleset | Stored ruleset identity; include built-in IDs 0–3 only |
| HP/CS/OD/AR | Persisted difficulty values |
| Audio/preview | Stored metadata; actual import references are determined from verified selected bytes |
| BPM | Lazer's duration-weighted most-common BPM, not the parser's first uninherited timing point |
| Length | Lazer playable length in milliseconds, including duration objects; convert consistently for existing seconds-based display/filter fields |
| Total objects | `TotalObjectCount`; `-1` is unknown |
| Circles/sliders/spinners and absolute first/last timestamps | Not persisted individually; unknown, not fabricated |

The existing `LocalBeatmap` assumes parsed object-type counts and absolute timestamps. Update filters and tooltips to use nullable total object count and display unknown honestly. Unknown does not match numeric count predicates and must not become zero or a default measured value. Keep stable parser semantics as they are; legacy dictionaries may derive total count from an actual category breakdown.

Keep physical hash-store path, logical `.osu` filename, online IDs, Realm GUIDs, MD5 and SHA-256 separate. Use graded failure handling: incompatible required schema fails refresh; malformed required identities/file links skip individual rows with diagnostics; missing optional descriptive metadata is unknown. Validate property/link types and finite numeric values. An optional missing collection table continues to mean no collections. Do not fall back to whole-library blob parsing.

Normalize MD5 once. Filter to visible supported entries before choosing a deterministic representative for duplicate MD5s, for example by set GUID, beatmap GUID and filename ordering. Retain alternate provenance for diagnostics/import fallback. Use one mapset identity helper for groups, check propagation, summaries and result counts. Preserve established empty-map behavior when stored object count says empty; unknown counts remain browseable and are checked at import.

Replace `scan_lazer_library()` in `desktop/training_library.py:378` with helper catalog projection and Python validation. Reuse `_resolve_collections()` and preserve MD5-based missing collection membership reporting.

## 4. Integrate indexed selected imports

Update `desktop/training_datasets.py` while preserving public picker/job request formats.

- Preserve `_read_lazer_manifest()`'s list-of-mapsets contract and optional collection-output argument. Replace its snapshot-copy/PowerShell internals with helper manifest mode.
- Keep manifest mode compatible with file-mapping-only schemas for whole-source imports. Rich catalog/indexed-selection mode may require beatmap identity tables, but optional browsing fields must not become mandatory for existing whole-source import fixtures.
- Pass an MD5-to-beatmap/file index into `_stage_lazer()` at `desktop/training_datasets.py:647`. Resolve requested checksums from database metadata before opening blobs; remove the current strategy of opening every `.osu` to discover its MD5 around line 737.
- Re-read current database mappings when importing. Cached browsing metadata is never proof of file existence or integrity.
- Verify each selected `.osu`'s SHA-256 against the Realm hash and recompute/compare its MD5. Parse only selected verified maps to discover audio references, then stage/hash only the referenced audio.
- Treat files deleted or changed after the frozen database read as explicit per-map skips. A frozen Realm view does not freeze external files in the content store.
- Import at most one verified candidate per selected checksum, trying deterministic alternate provenance if applicable. Never let unmatched or explicit-empty selections broaden into whole-source imports.
- Preserve path containment, safe entry names, size/entry limits, per-map error behavior, cancellation, dataset atomic publication/rollback, and unselected-content isolation.
- Preserve lazer `selected_paths=None`, MD5 selections, stable/prepared actual paths, explicit-empty-selection rejection, and metadata/tag override payload formats.
- Make preview and import share selection-aware staging so their expected outcomes agree.
- Update runtime errors/docs to remove obsolete close-lazer and PowerShell instructions for the new reader.

## 5. Application-lifetime memory catalog/cache

Own a bounded in-memory catalog service outside individual picker dialogs and share it from `desktop/training_page.py:_open_dataset_picker()`.

- Key entries by canonical data root, projection/protocol version and trusted Realm runtime identity/version. Include a best-effort source fingerprint: file identity when available, size and nanosecond mtime.
- Capture fingerprints before opening and after frozen snapshot materialization. Cache only when they match. If they differ, return the coherent result uncached; never stamp it with the later fingerprint.
- Reuse on reopening only when the fingerprint matches. Equality is a freshness heuristic, not Realm transaction identity, especially while a writer remains active. Explicit Refresh always performs a new Realm read even if stat fields match.
- Cache immutable catalog/search metadata only. Keep checkbox selection, votes, edits and failures separate.
- Publish a replacement only after full extraction. On failure/cancel, retain the last successful same-source catalog and report that it may be stale. Never reuse a catalog from another root.
- Bind every async request/result to source root/type and generation. Ignore late stale completions. Source edits invalidate import eligibility until a matching catalog is installed; `picker_result()` uses the catalog's source provenance rather than editable source controls.
- On same-source refresh, preserve surviving checks/overrides by normalized MD5, prune removed selection keys and report removals. Do not carry state between unrelated roots.

## 6. Picker model integration and UI behavior

**Part 6a model construction is complete and tested. Part 6b must integrate it into the existing dialog.** Inspect the current working tree and handoff before editing; coordinate the already-reported invalid-GUID grouping test failure with the Part 3a owner/successor.

Integrate `desktop/dataset_picker_model.py` into `desktop/dataset_picker.py` using a `QTreeView`, `QAbstractItemModel`, and membership filtering proxy. Avoid reimplementing model state or duplicating Part 6a code.

- Prepare normalized records, group membership, indexes and search data off the GUI thread; install completed snapshots atomically rather than rebuilding item-by-item.
- Calculate display/tooltips on demand; use uniform row heights and bounded widths; avoid global content sizing during initial load.
- Keep selected MD5s, group selected counts, votes and overrides in model-owned stable-key state independent of proxy/source indexes. Batch bulk operations and emit targeted model notifications.
- Parent checkbox operations include filtered children; parent partial state includes all children. Select-visible affects only current matches. Filtering never clears hidden selections.
- Preserve distinct mapper tags, explicit community votes and manual override state, including missing/empty/null override precedence and selected-only output patches.
- Start with collapsed sets, explicit expand/collapse controls, and matching difficulty disclosure during searches. Do not create a widget instance for every difficulty.
- Debounce search around 150 ms while retaining `search_maps()` semantics: quoted phrases, AND tokens, exact IDs/modes, collection intersection and unknown numeric behavior.
- Compute matches over immutable prepared data off-thread and publish only the latest source/query generation. Proxy filtering should use membership state rather than expensive repeated row predicates.
- A visible-only bulk action must apply the latest pending search result before acting. It cannot use stale visibility.
- Keep current unparented worker/reaper lifecycle and override delegate restrictions. Cancel timers/work at shutdown and reject callbacks to deleted/replaced models.
- Community API calls remain explicit; do not add scan-time API activity.

## 7. Tests and acceptance

Use the repository's unittest and offscreen Qt conventions. Migrate old tests away from `QTreeWidgetItem` internals toward model indexes, roles and user-visible outcomes. Existing seams include `tests/test_client_catalog.py`, `tests/test_dataset_picker_qt.py`, `tests/test_dataset_selection.py`, `tests/test_dataset_selection_jobs.py`, and Realm/import fixture tests in `tests/test_training_datasets.py`.

### Realm reader proof

Use separate synthetic writer and reader processes to test coherent linked-table generations, writer progress, allowed sidecars, no reader commits, missing/replaced database behavior, incompatible schema/file formats, cancellation, runtime mismatch and disposal. Test actual Realm serialization with empty/singleton collections, per-difficulty metadata differences, null optional links, unknown counts, duplicate identities, hidden/deleted/custom rulesets, malformed hashes and missing optional properties. Run synthetic tests before any local live-lazer smoke test.

### Catalog/import boundary

Prove catalog browsing succeeds with missing/inaccessible blobs and opens zero `.osu` or audio blobs. Prove selected import does not open unrelated beatmaps, verifies selected SHA-256 and MD5, stages referenced audio only, reports disappeared/mismatched blobs, handles duplicate candidates deterministically and never broadens selection. Preserve file-only whole-source manifests and preview/import agreement.

### Picker/cache

Use `QAbstractItemModelTester` where available. Test group/child check propagation, filtered hidden selection, collections, duplicate MD5s, local sets without online IDs, rapid search coalescing, bulk action during debounce, proxy-to-source override edits, same-root refresh, root change, cache invalidation/replacement, stale scan/API/search completion and shutdown during each async operation. Preserve successful empty vote refresh and all missing/empty/null override semantics.

### Required suites

Run focused and related tests, including:

- `test_dataset_picker_model_qt.py`
- `test_dataset_picker_qt.py`
- `test_client_catalog.py`
- `test_training_library.py`
- `test_dataset_selection.py`
- `test_dataset_selection_jobs.py`
- `test_training_datasets.py`
- `test_training_qt.py`
- `test_training_jobs.py`
- Relevant tag/tokenizer tests when the environment supports their dependencies

Use `QT_QPA_PLATFORM=offscreen` for headless Qt. Report native/dependency skips honestly. Re-run the current failing invalid-GUID grouping regression after coordinating with its owner.

### Performance

Instrument helper startup/open/freeze, projection, serialization, Python decoding/indexing, model installation and end-to-end Scan. Record eligible map/set counts, exclusions, Realm/runtime/helper versions and database size. Run at least three fresh-app trials with ordinary OS caching; every end-to-end trial must satisfy five seconds before claiming the target. Report cold-disk timing separately. Measure cache reopen and search/selection responsiveness separately. Continue to use the 50k synthetic model timings as component benchmarks, not as a live-library acceptance result. If the target misses, profile and fix the dominant phase before declaring completion.

After the synthetic safety proof passes, smoke test while lazer is running: scan, search, select collections/maps, edit overrides, refresh after library changes, reopen through cache, cancel work, and preview/import a small selected subset into a new temporary dataset directory.

## Files and delivery

Expected integration changes: `desktop/training_library.py`, `desktop/training_datasets.py`, `desktop/dataset_picker.py`, `desktop/training_page.py`; reuse the completed `desktop/dataset_picker_model.py` and its tests. Add `desktop/lazer_reader.py`, helper project/source/publish scripts under `tools/lazer_reader/`, plus focused reader/cache/import tests. Extend existing tests rather than creating parallel contracts.

Update `TRAINING_GUI.md` with helper artifact/setup, runtime/platform support, live scanning and Refresh, stored BPM/length/count semantics, unknown values, exclusions and import validation. Correct the claim that choosing the lazer root imports archives from its `exports/` folder. Keep generated outputs ignored.

At the start of implementation, inspect current instructions and `git status`; preserve all existing uncommitted work. Do not reset files or commit/push without a separate request. Final delivery includes implementation, local helper artifact, relevant test results, measured performance and explicit disclosure of any unmet Realm-safety or five-second gate.
