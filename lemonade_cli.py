import subprocess
from typing import Optional, List
from types import SimpleNamespace

class LemonadeCLI:
    def __init__(self):
        '''
        Serve LLMs on CPU, GPU, and NPU.

        options:
          -h, --help     show this help message and exit
          -v, --version  Show version number

        Available Commands:

            serve        Start server
            status       Check if server is running
            stop         Stop the server
            list         List recommended models and their download status
            pull         Install an LLM
            delete       Delete an LLM
            run          Chat with specified model (starts server if needed)
        '''
        self.model_name = None

    def run_subprocess(self, command: str, arg: Optional[str] = None):
        command = ["lemonade-server-dev", command]
        if arg:
            command.append(arg)

        try:
            process = subprocess.Popen(command, stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT, text=True, bufsize=1)

            output_lines = []
            for line in process.stdout:
                print(line, end='')  # Print each line as it is received
                output_lines.append(line)

            process.wait(timeout=300)  # Wait for the process to complete
            return SimpleNamespace(returncode=process.returncode, stdout=''.join(output_lines), stderr="")

        except Exception as e:
            raise e

    def serve(self):
        return self.run_subprocess("serve")

    @property
    def server_running(self):
        return self.check_result(self.run_subprocess("status"))

    def stop_server(self):
        return self.check_result(self.run_subprocess("stop"))

    def delete_model(self, model_name):
        return self.check_result(self.run_subprocess("delete", model_name))

    def chat(self, model_name):
        return self.check_result(self.run_subprocess("run", model_name))    

    def model_exists(self, model_name: str):
        '''Check if the model is available in lemonade-server-dev.'''
        available_models = self.all_server_models()
        if available_models:
            return model_name in available_models
        else:
            return False

    def model_downloaded(self, model_name: str):
        '''Check if the model is downloaded in lemonade-server-dev.'''
        available_models = self.downloaded_server_models
        if available_models:
            return model_name in available_models
        else:
            return False

    def pull_model(self, model_name):
        '''Pull the model using lemonade-server-dev.'''
        result = self.run_subprocess("pull", model_name)
        if result:
            return result
        else:
            return False

    def all_server_models(self):
        '''List all models in lemonade-server-dev.'''
        result = self.run_subprocess("list")

        if not self.check_result(result):
            return False 

        if hasattr(result, "stdout"):
            return self._parse_model_list(result.stdout)
        else:
            return False

    def check_result(self, result):
        if not result.returncode == 0:
            return False
        else:
            return True

    def _parse_model_list(self, model_list, downloaded_only = False):
        lines = model_list.strip().split("\n")
        if len(lines) < 3:
            return []

        available_models = []
        for line in lines[2:]:
            parts = line.split()

            if len(parts) < 2:
                continue

            model_name = parts[0]
            downloaded = parts[1]
                
            if not downloaded_only:
                available_models.append(model_name)

            elif downloaded == "Yes":
                available_models.append(model_name)

        return available_models

    @property
    def downloaded_server_models(self):
        """List models available in lemonade-server-dev.
         Model Name                           Downloaded    Details
        -----------------------------------  ------------  --------------
        DeepSeek-R1-Distill-Llama-8B-Hybrid  Yes           reasoning
        DeepSeek-R1-Distill-Llama-8B-NPU     No            -
        Llama-3.1-8B-Instruct-Hybrid         Yes           -
        Llama-3.2-1B-Instruct-Hybrid         Yes           -
        Llama-xLAM-2-8b-fc-r-Hybrid          Yes           -
        Mistral-7B-v0.3-Instruct-Hybrid      Yes           -
        Mistral-7B-v0.3-Instruct-NPU         Yes           -
        Phi-3.5-Mini-Instruct-NPU            Yes           -
        Qwen-2.5-7B-Instruct-Hybrid          Yes           -
        Qwen-2.5-7B-Instruct-NPU             Yes           -
        
        """
        result = self.run_subprocess("list")

        try:
            available_models = self._parse_model_list(result.stdout, downloaded_only = True)
            return available_models

        except Exception as e:
            pass

        return []
