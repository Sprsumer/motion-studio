#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
ROOT="$(cd .. && pwd)"
REMOTE="$(git -C "$ROOT" remote get-url origin)"

VITE_BASE=/motion-studio/ npm run build
cd dist
rm -rf .git
touch .nojekyll
git init -q
git checkout -q -b gh-pages
git add -A
git commit -q -m "Deploy Motion Studio site"
git push -f "$REMOTE" gh-pages
echo "Deployed to gh-pages. Enable Pages: Settings -> Pages -> Source: gh-pages / root."
