#!/usr/bin/env bash
# Run before every push: fails if anything that looks private is tracked or about to be.
# Generic patterns below; site-specific ones (cohort ID formats, cluster paths, gateway names) go one per line in
# .release_patterns, which is git-ignored so the patterns themselves are never published.
set -u
cd "$(dirname "$0")/.."
files=$( (git ls-files; git ls-files --others --exclude-standard) | sort -u)
bad=0
pat='/home/[a-z]|sk-[A-Za-z0-9]{20,}|sk-ant-|BEGIN (RSA|OPENSSH) PRIVATE'
[ -f .release_patterns ] && pat="$pat|$(grep -v '^#' .release_patterns | grep . | paste -sd'|')"
for f in $files; do
  [ -f "$f" ] || continue
  [ "$f" = scripts/check_release.sh ] && continue
  if grep -nEI "$pat" "$f" >/dev/null 2>&1; then echo "PRIVATE-LOOKING TEXT: $f"; grep -nEI "$pat" "$f" | head -3; bad=1; fi
  case "$f" in *.jsonl|*.tsv|*.pkl|*.embed|*.html) [ "${f#examples/}" = "$f" ] && [ "${f#reference_data/}" = "$f" ] && { echo "DATA FILE TRACKED: $f"; bad=1; };; esac
  sz=$(stat -c %s "$f"); [ "$sz" -gt 1000000 ] && [ "${f#reference_data/}" = "$f" ] && { echo "LARGE FILE (>1 MB): $f"; bad=1; }
done
[ $bad = 0 ] && echo "check_release: clean ($(echo "$files" | wc -l) files)"
exit $bad
