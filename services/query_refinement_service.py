class QueryRefinementService:

    def __init__(self):
        self.corrections = {
            "impcat": "impact",
            "succes": "success",
            "manhatan": "manhattan",
            "projecct": "project",
            "wirld": "world",
            "infomration": "information",
        }

    def correct_spelling(self, query):
        words = query.lower().split()
        corrected = []

        for word in words:
            corrected.append(self.corrections.get(word, word))

        return " ".join(corrected)

    def suggest_query(self, query):
        return query.strip()

    def refine(self, query):
        corrected_query = self.correct_spelling(query)
        suggested_query = self.suggest_query(corrected_query)

        return {
            "original_query": query,
            "corrected_query": corrected_query,
            "suggested_query": suggested_query,
        }
