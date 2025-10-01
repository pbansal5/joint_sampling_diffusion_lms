OUTFILE=/work/09883/parikshitb52/vista/diffusion/EAGLE/debug/diffusion_model_diffusing_response_coder.json

curl https://api.inceptionlabs.ai/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer sk_6423e2590b7580785d4d41def832465f" \
  -d '{
    "model": "mercury-coder",
    "messages": [
      {"role": "user", "content": "What is a diffusion model?"}
    ],
    "max_tokens": 1000,
    "stream": true,
    "diffusing": true
  }' > $OUTFILE
