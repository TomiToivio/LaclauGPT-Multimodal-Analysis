# Multimodal Social Semiotics of Populism

* Step 1 creates a transcript of the video with timestamps.
* Step 2 analyzes the entire video. Also provides timestamps.
* Step 3 analyzes frames extracted from the key timestamps.
* Step 4 summarizes the results of steps 1-3 and creates the final analysis.
* Step 5 converts the output to machine-readable JSON.

## Sources

Multimodal analysis is based on these sources.

Kress, G. (2010). Multimodality: A Social Semiotic Approach to Contemporary Communication. Routledge. Particularly Chapters 4–7 on social semiotic theory, modes, meaning-making and design.

Moreno Barreneche, S. (2023). The Social Semiotics of Populism. Bloomsbury Academic. Particularly Chapters 3–6 on socio-semiotic methodology, political meaning, collective identities and populist leadership.

## Data Format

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

