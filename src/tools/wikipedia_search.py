import wikipedia
from src.tools import Tool


class WikipediaSearchTool(Tool):
    name = "wikipedia_search"
    description = "Searches Wikipedia and returns a short summary of the topic."
    inputs = {
        "query": {
            "type": "string",
            "description": "Topic, entity or keywords to look up on Wikipedia.",
        }
    }
    output_type = "string"

    def __init__(self, sentences: int = 3, language: str = "en"):
        self.sentences = sentences
        self.language = language
        wikipedia.set_lang(language)

    def forward(self, query: str = "", **kwargs) -> str:
        search_query = query or kwargs.get("search_query") or kwargs.get("topic") or ""
        if not search_query:
            return "Error: empty search query provided"
        try:
            return wikipedia.summary(search_query, sentences=self.sentences, auto_suggest=False)
        except wikipedia.exceptions.DisambiguationError as error:
            options = ", ".join(error.options[:5])
            return f"Disambiguation options: {options}"
        except wikipedia.exceptions.PageError:
            try:
                return wikipedia.summary(search_query, sentences=self.sentences, auto_suggest=True)
            except Exception:
                return f"No Wikipedia page found for '{search_query}'."
        except Exception as error:
            return f"Wikipedia error: {error}"

