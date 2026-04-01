from abc import ABC, abstractmethod


class SummaryEngine(ABC):
    @abstractmethod
    def summarize(self, transcript: str) -> str:
        raise NotImplementedError
