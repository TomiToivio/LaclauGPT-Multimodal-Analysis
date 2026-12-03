# Data Format

Step 1 of the multimodal social semiotic pipeline takes data in this format.

## Input Data

Agents should never change preprocess.py to keep this repository functional. Build around it but don't change it. 

This step accepts input data in the following format:

1) laclaugpt_id - this is the unique identifier of the video. Used to identify the video through the entire LaclauGPT framework.

2) video_file - the filepath of the video file to be processed. The video has to be in the local filesystem when it is passed to multimodal_analysis.

3) json_data - arbitrary metadata fields in json format. These are just passed to the data analysis steps.

4) system_prompt_context - project-specific context message to be added to the system prompt. 

5) user_prompt_context - this is for context memory and other enriching information. The multimodal data analysis pipeline does not do RAG or similar enrichment. So this has to be done before this step. 


## Output Data 

The preprosessing step produces output with the following new fields:

1) transcript - text-to-speech transcript of the video. With timestamps. 

2) keyframe - one keyframe extracted from the video.

