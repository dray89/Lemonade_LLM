



MODEL_NAME = "Llama-xLAM-2-8b-fc-r-Hybrid"

PROMPT_FILE_PATH = "C:/Users/debra/lemonade_llm/prompts/test_prompts.csv" #Supports .json, .csv; 
#csv file should be setup with both 'prompt' and 'system_instruction' columns
#.json file should be a list of dictionaries with 'prompt' and 'system_instruction' keys for each dictionary
OUTPUT_FILE_PATH = "C:/Users/debra/lemonade_llm/prompts/test_responses.csv" #.json file to save output to

# Put in your own model parameters here
#TOKENIZER = None 
TEMPERATURE = 1
TOP_P = 1
REPETITION_PENALTY = 1
DO_SAMPLE = True
EARLY_STOPPING = True
NO_REPEAT_NGRAM_SIZE = 2
NUM_BEAMS = 4
PAST_PRESENT_SHARE_BUFFER = 1024
MIN_LENGTH = 10
MAX_NEW_TOKENS = 1024
MAX_LENGTH = 2048


