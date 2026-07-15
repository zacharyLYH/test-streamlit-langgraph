1. Download `uv`
2. `chmod 777 setup.sh`
3. `./setup.sh`
4. Get `OPENROUTER_API_KEY` and `OPENROUTER_MODEL=openrouter/free`
5. In VSCode do `Cmd + ,`. Search for `python.analysis.typeCheckingMode`. Change from `Off` to `Standard`
6. To test image, use a small image and change `OPENROUTER_MODEL` to `nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free`