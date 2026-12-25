# Versioned Configuration Migration

When a new release of your application changes its TOML configuration, users still have the old file. With these helpers your application can upgrade that file on its own and keep the user's values, comments, unknown fields and formatting.

The API is split into two modules:

- `octolib::utils::config_migration` parses versions, runs an ordered migration chain, and provides helpers for copying fields from an embedded template.
- `octolib::utils::config_file` lets one process upgrade at a time, writes a backup named after the old version, and replaces the configuration atomically: after a crash the file is either the old one or the new one, never half of each.

Your application still defines its configuration fields, the embedded default template, the migration steps, and the final check that the result is valid.

## Define the version contract

Keep a root-level integer `version` in the default template and embed that template in the binary:

```toml
version = 2

[model]
name = "openai:gpt-5.6"

# Added in version 2.
[cache]
enabled = true
```

```rust
const DEFAULT_CONFIG: &str = include_str!("../config-templates/default.toml");
```

Embed the template with `include_str!`. A released binary must use the template it was built with, not a file from a source checkout that may belong to another release.

If your early releases had no `version` field, find out which schema version they match and set it with `with_missing_version`. Do not treat a missing version as the newest schema: those files would then never be upgraded.

## Define sequential migration steps

Each step goes up by one schema version. `MigrationPlan` runs the steps the file needs in order and updates the root `version` field after each successful step.

```rust
use anyhow::Result;
use octolib::utils::config_migration::{
    merge_missing,
    toml_edit::DocumentMut,
    MigrationPlan,
    VersionMigration,
};

fn migrate_v1_to_v2(
    document: &mut DocumentMut,
    template: &DocumentMut,
) -> Result<()> {
    // Version 2 introduced the whole [cache] section. Existing user values win.
    merge_missing(document.as_table_mut(), template.as_table(), "cache")
}

fn migration_plan() -> MigrationPlan {
    MigrationPlan::new(
        "myapp",
        vec![VersionMigration {
            from: 1,
            to: 2,
            apply: migrate_v1_to_v2,
        }],
    )
    // Use only when released unversioned configs are known to be schema v1.
    .with_missing_version(1)
}
```

When a later release introduces version 3, add a `2 -> 3` step. Do not put the new change into `1 -> 2`: users who are already on version 2 would never get it. The chain must work from every version you still support.

Useful helpers are:

- `copy_missing_item`: copy one template field only when the user does not have it.
- `merge_missing`: fill in the missing fields under a key, at every level, and keep the user's values.
- `ensure_table`: copy a missing table from the template, then return it for more targeted edits.
- `required_table` and `required_table_mut`: get a table that must exist, or an error that says which one is missing.
- `copy_item`: insert an item from the template, or replace the user's item with it. For ordinary additions use the helpers above, which do not overwrite anything.

Your migration functions must not set `version`; `MigrationPlan` does that. Keep each function small, make it give the same result every time, and expect fields in the file that you do not know.

## Load, validate, and persist safely

Upgrade an outdated file in this order:

1. Read its exact bytes.
2. Build the migrated TOML in memory.
3. Deserialize and validate the migrated result with the application's normal parser.
4. Write the original bytes to `config.toml.v<N>.<digest>.bak`.
5. Atomically replace `config.toml`, preserving its permissions.

The following example creates no lock file for a configuration that is already current. After it gets the lock, it reads the file and runs the plan again, because another process may have finished the migration in the meantime.

```rust
use anyhow::{Context, Result};
use octolib::utils::{
    config_file::{apply_migration, atomic_write, with_lock},
    config_migration::MigrationPlan,
};
use serde::Deserialize;
use std::{fs, path::Path};

#[derive(Debug, Deserialize)]
struct AppConfig {
    version: u32,
    model: ModelConfig,
    cache: CacheConfig,
}

#[derive(Debug, Deserialize)]
struct ModelConfig {
    name: String,
}

#[derive(Debug, Deserialize)]
struct CacheConfig {
    enabled: bool,
}

fn parse_and_validate(content: &str) -> Result<AppConfig> {
    let config: AppConfig = toml::from_str(content).context("invalid configuration")?;

    if config.model.name.trim().is_empty() {
        anyhow::bail!("model.name must not be empty");
    }

    Ok(config)
}

fn load_existing_locked(path: &Path, plan: &MigrationPlan) -> Result<AppConfig> {
    let original = fs::read_to_string(path)
        .with_context(|| format!("failed to read {}", path.display()))?;

    let Some(migration) = plan.migrate(&original, DEFAULT_CONFIG)? else {
        // Another process may have migrated the file before this lock was acquired.
        return parse_and_validate(&original);
    };

    // Validate before touching the user's file.
    let config = parse_and_validate(&migration.content)?;
    apply_migration(path, original.as_bytes(), &migration)?;
    Ok(config)
}

fn load_config(path: &Path) -> Result<AppConfig> {
    let plan = migration_plan();

    if !path.exists() {
        return with_lock(path, || {
            // Another process may have created it while this process waited.
            if path.exists() {
                return load_existing_locked(path, &plan);
            }

            let config = parse_and_validate(DEFAULT_CONFIG)?;
            atomic_write(path, DEFAULT_CONFIG.as_bytes(), None)?;
            Ok(config)
        });
    }

    let original = fs::read_to_string(path)
        .with_context(|| format!("failed to read {}", path.display()))?;

    if plan.migrate(&original, DEFAULT_CONFIG)?.is_none() {
        // Current configurations are parsed but not rewritten, backed up, or locked.
        return parse_and_validate(&original);
    }

    with_lock(path, || load_existing_locked(path, &plan))
}
```

The example uses `toml` and `serde` in the application to check the result. Which types and rules you check against is up to your application; octolib does not prescribe any.

## File behavior

For `config.toml`, the helpers create these files next to it:

- `.config.toml.lock`: the lock file. It stays there on purpose: if it were deleted, two processes could each lock a different file and both upgrade at once.
- `config.toml.v1.<digest>.bak`: the exact content before a migration that started at version 1. `<digest>` is a short hash of that content.
- `.config.toml.<uuid>.tmp`: a temporary file used for the atomic replacement. It is gone after the replacement, or after an error that octolib handles.

Running a migration again is safe. If a backup with the same content exists, octolib keeps it. If the user changed the file between two runs, the hash differs, so the new backup gets its own name and the earlier one stays.

`atomic_write` syncs the temporary file to disk before the rename and, on Unix, syncs the parent directory afterward. `apply_migration` also gives the new file the permissions of the original.

## Failure and compatibility rules

- A configuration newer than the embedded template is rejected. So an older binary cannot silently downgrade a newer file.
- `migrate` returns an error if a step is missing, does not raise the version, or goes past the template's version.
- If the user's TOML is invalid, or the migrated configuration does not pass your check, the original file is not touched.
- `Ok(None)` from `MigrationPlan::migrate` means the file is already current; leave it byte-for-byte unchanged.
- If there is no configuration yet, write the embedded template as it is. The migration helpers are for files a user already has.
- Do not migrate by reading the file into your types and writing it out again. That loses the comments and formatting these helpers keep.
- Do not copy every new default into every existing file. Add only the fields the new schema needs, so that users do not find settings in their file that they never asked for.

For API-level details, see the rustdoc for `utils::config_migration` and `utils::config_file`.
