# The recipe's TUNE and MENTAT knobs translated into gr8 launcher options, sourced by entrypoint.sh and bin/gr8.
#   TUNE=speed (default):   bit201-k4sh (bit201 routed experts + all 43 shared experts at K4, 78.8 GB; +0.25 GiB vs
#                           stock bit201, zero speed loss, -13.0% KL, HumanEval 93.3%, 42K toolcall 0/40, RealMark C+).
#   TUNE=balanced:          bit248-opt (shared K4 + top-5,700 KL-sensitivity x hot-rank routed K3 peaked on L15-22,
#                           96.5 GB; -52.1% KL to 0.0597, HumanEval 96.3%, GSM8K 96.8%, 42K toolcall 0/40,
#                           agent_tools 10/10 — matches/beats 4-bit k4 in half the host RAM of k3).
#   TUNE=quality:           k3-k4sh (full 3-bit K3 routed experts + all 43 shared experts at K4, 117.4 GB; -13.7% KL
#                           vs stock k3 to 0.0391 nats, 95.3% top-1 vs k4).
#   TUNE=max-quality:       full 4-bit K4 routed experts (VARIANT=k4, 156.4 GB; requires >= 128 GiB host RAM).
# An explicit VARIANT in .env always wins over TUNE (stock HF manifests like bit201 or k3 still work directly).
case "${TUNE:-speed}" in
  speed)       VARIANT=${VARIANT:-bit201-k4sh} ;;
  balanced)    VARIANT=${VARIANT:-bit248-opt} ;;
  quality)     VARIANT=${VARIANT:-k3-k4sh} ;;
  max-quality) VARIANT=${VARIANT:-k4} ;;
  *) echo "TUNE=$TUNE: want speed (the default), balanced, quality or max-quality (README.md, \"Settings\")" >&2; exit 2 ;;
esac
export VARIANT

case "${MENTAT:-0}" in
  0) unset MENTAT; export PEERS=${PEERS:-127.0.0.1} ;;
  1) unset PEERS; export MENTAT=localhost ;;
  localhost) unset PEERS ;;
  *) echo "MENTAT=$MENTAT: want 0 (this box alone) or 1 (register with the mentat cluster)" >&2; exit 2 ;;
esac

# gr8 takes GLM-5.3-Flash's k2, k3 and k4 by name, and any other manifest as a path.
# Check recipe-bundled manifests first, then the HF cache or local MODEL directory.
RECIPE_DIR=${RECIPE_DIR:-/opt/glm53f-pro6000}
hf='^https://huggingface\.co/([^/@]+)/([^/@]+)@([0-9a-f]{40})$'
if [[ ${VARIANT:-} && $VARIANT != k[234] && $VARIANT != */* ]]; then
  if [[ -f ${RECIPE_DIR}/manifests/exlr8-manifest-${VARIANT}.json ]]; then
    export VARIANT=${RECIPE_DIR}/manifests/exlr8-manifest-${VARIANT}.json
  elif [[ ${MODEL:-} =~ $hf ]]; then
    export VARIANT=${MODEL_CACHE:-/var/lib/gr8/cache}/hf/${BASH_REMATCH[1]}--${BASH_REMATCH[2]}/${BASH_REMATCH[3]}/manifests/exlr8-manifest-$VARIANT.json
  elif [[ -n ${MODEL:-} && -f ${MODEL}/manifests/exlr8-manifest-$VARIANT.json ]]; then
    export VARIANT=${MODEL}/manifests/exlr8-manifest-$VARIANT.json
  fi
fi
unset hf
