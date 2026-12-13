#!/bin/sh
# run from anywhere; serves project root so ../runs resolves
cd "$(dirname "$0")/.." && exec python3 -m http.server 8600
