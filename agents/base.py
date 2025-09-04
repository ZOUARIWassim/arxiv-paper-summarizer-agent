from abc import abstractmethod

class BaseAgent:
    
    @abstractmethod
    def run(self, input_data):
        raise NotImplementedError("Each agent must implement a run() method")