# Editing masks

The panel stays open after Apply. You can select different photos in Metashape, return
to the panel, choose classes and apply another operation. The active chunk/frame and
selected photos are captured at each Apply. Changing the project during processing stops
imports; completed changes are kept. Save the project after reviewing your work.

All operations below describe **excluded pixels**, regardless of PNG brightness.
Let A be the current exclusion mask and B the mask composed from the selected classes.

| Operation | Result | Typical use |
|---|---|---|
| Add to mask (union) | A ∪ B | Add cars to an existing vegetation mask |
| Replace from selected classes | B | Rebuild from vegetation + people, removing earlier category choices |
| Unmask selected classes (subtract) | A ∖ B | Restore pixels identified as buildings |
| Keep only the intersection | A ∩ B | Retain only excluded pixels also selected by the new categories |
| Toggle selected areas (XOR) | A △ B | Switch exclusion in the selected regions |
| Remove masks | Empty exclusion set | Clear the masks on the target photos |
| Invert current masks | Complement of A | Swap kept and excluded regions |

Unchecking a class only changes B. It does not undo a previous Add operation. Use
Replace for repeatable category tuning, or Subtract for targeted restoration. Replace
also replaces manual mask edits; Add preserves them. There is one-photo rollback on
an import failure, not a persistent undo history for successful operations.

With no existing mask, A is empty: Subtract and Intersect leave it empty, Union/Replace/XOR
apply B, and Invert excludes the entire image. Remove masks and Invert need no AI.
An empty category selection disables Apply except for those two direct operations.

## Suggested workflow

1. Select a few representative photos. Keep Vegetation enabled and turn on **Save
   analysis for reuse**; select a cache budget large enough for the collection.
2. Apply **Replace**. Review boundaries and isolated elements.
3. Choose other classes, a threshold or expansion. Apply Replace again to rebuild, or
   Add/Subtract to modify the current mask. Matching analyses are reused. Choose Full for unrestricted combinations and thresholds.
4. Use **Saved analysis only** when you want missing entries reported without starting AI.
5. Apply the tuned selection to additional photos, then review and save the project.

The finishing step (gap closing and expansion) is applied to B before its boolean
combination with A. Expansion on Subtract therefore restores a broader region too.
Selecting a whole building group can include windows, walls and doors; select individual
leaves when that is too broad. Semantic classes can be mistaken or missed, so boolean
operations do not guarantee recovery of exact object boundaries.
