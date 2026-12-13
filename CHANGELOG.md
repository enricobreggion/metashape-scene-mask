# Changelog

## 1.0.0 — First public release

- Select any of 150 classes by group or individually in a persistent Metashape panel.
- Create, add, subtract, intersect, toggle, invert or clear masks for selected photos.
- Group mask, cache and processing controls into tabs and show the active reuse policy.
- Bound retries after GPU initialization failure and restore prior data after failed cache replacement.
- Reduce repeated source reads and quota scans. Validate Compact selections during preflight.
- Convert Full entries offline in Manage cache, with optional removal after verification.
- Default to All 150 for arbitrary binary unions at fixed thresholds. Retain Compact and Full.
- Reuse optional full all-class predictions with automatic or custom storage limits.
- Process existing matches before missing photos to avoid evicting pending matches.
- Overlap GPU inference with bounded CPU work and decode saved views in parallel.
- Keep low-memory operation, per-photo imports, worker recycling and CPU recovery.
- Include setup scripts, usage guides, validation notes and a reproducible source archive.
