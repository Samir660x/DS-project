import wikipedia
from src.tools import Tool


class WikipediaSearchTool(Tool):
    name = "wikipedia"
    description = "Searches Wikipedia and returns a short summary."
    inputs = {
        "query": {
            "type": "string",
            "description": "Topic or entity to search",
        }
    }
    output_type = "string"

    def __init__(self, sentences: int = 3, language: str = "en"):
        self.sentences = sentences
        wikipedia.set_lang(language)

    def forward(self, query: str) -> str:
        try:
            return wikipedia.summary(query, sentences=self.sentences, auto_suggest=False)
        except wikipedia.exceptions.DisambiguationError as error:
            options = ", ".join(error.options[:5])
            return f"Disambiguation error: {options}"
        except wikipedia.exceptions.PageError:
            try:
                return wikipedia.summary(query, sentences=self.sentences, auto_suggest=True)
            except Exception:
                return f"No Wikipedia page found for '{query}'."
        except Exception as error:
            return f"Wikipedia error: {error}"
