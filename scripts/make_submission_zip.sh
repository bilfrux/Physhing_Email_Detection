#!/usr/bin/env bash
# Makes the submission zip for Moodle (layout from the project brief).
# Usage: bash scripts/make_submission_zip.sh   (or give another name as first argument)
# Writes Group_KHELIL_RECOPE_GALLOT_HUANG_OCC1_Project.zip at the root of the repository.
set -euo pipefail
NAME="${1:-Group_KHELIL_RECOPE_GALLOT_HUANG_OCC1_Project}"
cd "$(dirname "$0")/.."
TMP="$(mktemp -d)"; trap 'rm -rf "$TMP"' EXIT
D="$TMP/$NAME"
mkdir -p "$D/report" "$D/ai_governance" "$D/data" "$D/reports" "$D/presentation"

cp reports/latex/week4_final_report.pdf "$D/report/Report_${NAME}.pdf"
cp ai-governance/*.md "$D/ai_governance/"
cp ai-governance/*.md "$D/"   # the brief also shows them at the root
cp requirements.txt README.md run_all.sh LICENSE *.py "$D/"
cp presentation/FINAL.pptx "$D/presentation/"   # slides of the oral defence
cp data/README.md "$D/data/"   # no data (licences), only how to download it
rsync -a --exclude '__pycache__' --exclude '.DS_Store' src scripts "$D/"
rsync -a --exclude '.DS_Store' --exclude '*.log' reports/tables reports/figures reports/latex "$D/reports/"

rm -f "$NAME.zip"
(cd "$TMP" && zip -qr "$OLDPWD/$NAME.zip" "$NAME")
echo "wrote $NAME.zip"
