#!/usr/bin/env bash
# Re-vendor the BlueV3 reference text handling and its golden cases.
#   tests/golden/sync.sh /path/to/BlueV3 [ref]      (ref defaults to origin/docker-v3, the released branch)
# Writes src/blue_onnx/siteflow.py (site_flow.py with one import changed) and tests/golden/cases.jsonl.
# Never edit either by hand: change the reference in BlueV3, regenerate its golden file, then run this.
set -euo pipefail
v3="${1:?path to a BlueV3 checkout}"
ref="${2:-origin/docker-v3}"
here="$(cd "$(dirname "$0")/../.." && pwd)"
sha="$(git -C "$v3" rev-parse "$ref")"
{
  echo "# Vendored from BlueV3 site_flow.py at ${sha} (${ref}) by tests/golden/sync.sh. Do not edit:"
  echo "# change the reference in BlueV3, regenerate its golden cases, and re-run the script."
  echo "# The only change: blue_ipa.normalize_ipa is imported from blue_onnx.ipa_text (the same function)."
  git -C "$v3" show "${sha}:site_flow.py" | sed 's/^from blue_ipa import normalize_ipa$/from .ipa_text import normalize_ipa/'
} > "$here/src/blue_onnx/siteflow.py"
git -C "$v3" show "${sha}:tests/golden/cases.jsonl" > "$here/tests/golden/cases.jsonl"
echo "$sha" > "$here/tests/golden/SOURCE"
grep -q '^from .ipa_text import normalize_ipa$' "$here/src/blue_onnx/siteflow.py"
echo "vendored ${sha}: $(wc -l < "$here/tests/golden/cases.jsonl") golden cases"
