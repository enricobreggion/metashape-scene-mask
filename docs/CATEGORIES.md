# Masking categories

The tree offers all 150 checkpoint classes exactly once. Check a parent to select its
children, or expand it to choose individual classes. A filter searches groups and model
labels. The result is one mask for the selected classes, combined with existing masks
using the chosen operation. No additional model is loaded.

| Parent | Included subgroups / classes |
|---|---|
| Vegetation | Tree, plants/shrubs, palm, grass, flower |
| Buildings & parts | Building types; walls/columns; windows/doors; awnings/canopies |
| Vehicles | Road vehicles; bicycles/motorcycles; boats/ships; airplanes |
| People & animals | Person, animal |
| Street objects & fences | Lighting/supports/signals; signs; fences/railings; bins/benches/flags |
| Sky, ground & water | Sky; water; ground/landscape |
| Temporary objects | Tent, bag, box, barrel, basket |
| Other model classes (advanced) | Remaining indoor/outdoor classes from the checkpoint |

The following IDs remain accepted in older JSON configurations. They are compatibility
presets, not the new tree's parent IDs. Nonempty `classes` explicitly overrides them.

| Group ID | Interface label | ADE20K labels included |
|---|---|---|
| `vegetation` | Vegetation | `tree`, `plant`, `palm`; optionally `grass` and `flower` |
| `people` | People | `person` |
| `cars` | Cars & vans | `car`, `van` |
| `large_vehicles` | Buses & trucks | `bus`, `truck` |
| `bicycles_motorcycles` | Bicycles & motorcycles | `bicycle`, `minibike` |
| `streetlights` | Streetlights | `streetlight` |
| `poles` | Poles | `pole` |
| `signs_signals` | Signs & traffic lights | `signboard`, `traffic light`, `bulletin board`, `trade name` |
| `animals` | Animals | `animal` |
| `boats` | Boats & ships | `boat`, `ship` |
| `bins` | Waste bins | `ashcan` |
| `buildings` | Buildings | `building`, `house`, `skyscraper`, `hovel` |
| `walls_columns` | Walls & columns | `wall`, `column` |
| `windows_doors` | Windows & doors | `windowpane`, `door`, `screen door` |
| `fences_railings` | Fences & railings | `fence`, `railing`, `bannister` |
| `sky` | Sky | `sky` |
| `water` | Water | `water`, `sea`, `river`, `lake`, `waterfall`, `swimming pool` |
| `awnings_tents` | Awnings & tents | `awning`, `canopy`, `tent` |

These names come from the [pinned checkpoint configuration](https://huggingface.co/facebook/mask2former-swin-large-ade-semantic/blob/aa25c92404a40599614215e76514c79b427c7527/config.json).
Groups are deliberately explicit: `glass`, for example, is not presented as a reliable
transparent-window detector, and there is no invented wire or roof detector.

## Vegetation compatibility

The default selection remains tree, plant, palm, grass and flower. Grass and flowers can
be unchecked individually under Vegetation. **Vegetation only** restores all five.
Legacy `mask_grass` / `mask_flowers` flags are honored when loading group-based JSON.
The GUI saves explicit class labels after Apply.

The original multi-scale tiling, rotated fine tiles, native mask resolution, all EXIF
orientations, scaled expansion, selected-photo mode, merge behavior, temporary-file
cleanup, worker recycling, CPU retry, and per-camera rollback apply to every selection.
The previously removed leaf/branch-recovery model remains removed.

## Buildings and thin objects

Buildings & parts is off initially. Its parent includes architecture and individual
parts; expand it to select only building types, walls, windows or doors as needed. ADE20K has
no separate roof class in this checkpoint; roofs may be included in building predictions,
but complete roof coverage is not guaranteed.

Streetlights and general poles are separate leaves. Selecting both can include a wider
set of supports. Very thin poles, cables, leaves, or partially occluded objects may still
be missed. Mask expansion grows detected regions; it cannot detect an isolated object
that the network did not recognize. Review representative photos before a large run.

## Processing cost

The network already computes all 150 ADE20K class logits. Scene Mask sums only the
chosen classes, constructs one normalized score plane, and applies the same thresholds
and finishing rules as before. It never allocates one native-resolution plane per class.
The number of forward calls is independent of category count for the same views, batch
size, hardware, and retry behavior. Class reduction and final mask complexity can still
have a small effect on runtime and PNG size; no speed percentage is claimed.

Predictions for unselected classes are retained only when analysis saving is enabled.
See [Cache](CACHE.md) and [Editing masks](MASK_EDITING.md) for later reuse and boolean tuning.
