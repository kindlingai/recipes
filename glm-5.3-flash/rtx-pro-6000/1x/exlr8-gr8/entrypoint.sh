#!/bin/bash
# Apply this recipe's TUNE/MENTAT knobs (knobs.sh), then exec gr8's container entrypoint.
set -euo pipefail
. /opt/glm53f-pro6000/knobs.sh
exec /opt/gr8/docker/entrypoint.sh "$@"
