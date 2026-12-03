# Agent rules

Agents have to perform one task at a time. No more. Only what the issue tells you. Clear and simple. 

Branch multimodal-social-semiotics is now the default branch. This is used to simplify the code to a robust, minimalistic core. The bloated code is in main branch and multimodal-social-semiotics is cleaned of everything except the core analysis steps. 

After we have created a simple, clean and functional multimodal analysis pipeline, some of the useful code from main branch can be used in multimodal-social-semiotics. It is important to keep the analysis steps clean and functional. Agents are adviced to never change the code of the data analysis steps, build around the core code.

Other rules:

* Do not add a new test for each issue. Add a test for each data analysis step and other important functionalities, not for each issue. 

* Agents are not allowed to change the architecture of the repository. Build around the core functionality, not on top of the core functionality. 

* This repository is used to convert multimodal videos to text. After this the data analysis step processes them as text. This repository is only for social media videos like TikTok and Instagram, not for content based mostly on text. 

* This repository cannot use Ollama which is not able to process videos. VLLM is needed instead. This makes it different from the discourse analysis step which works with normal Ollama models.    

