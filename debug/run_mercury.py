import requests
import os 
import json 

response = requests.post(
    'https://api.inceptionlabs.ai/v1/chat/completions',
    headers={
        'Content-Type': 'application/json',
        'Authorization': 'Bearer sk_6423e2590b7580785d4d41def832465f'
    },
    json={
        'model': 'mercury-coder',
        'messages': [
            {'role': 'user', 'content': 'What is a diffusion model?'}
        ],
        'max_tokens': 1000,
        # 'stream' : True,
        # 'diffusing' : True,
    }
)
data = response.json()
# print (response)
# data = response

output_filename = 'diffusion_model_response.json'

# Get the directory of the current script
# This is not always reliable in all execution environments, but works for most local scripts
script_dir = os.path.dirname(os.path.abspath(__file__))
output_path = os.path.join(script_dir, output_filename)

# Save the JSON data to the file
with open(output_path, 'w') as f:
    json.dump(data, f, indent=4)  # Use indent for a human-readable format

print(f"Successfully saved API response to '{output_path}'")
