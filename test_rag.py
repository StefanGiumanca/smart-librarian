from rag import index_books, retrieve_books, build_context


index_books()

results = retrieve_books("I want a book about freedom and social control", n_results=3)

print("RAW RESULTS:")
print(results)
print("\n" + "=" * 50 + "\n")

context = build_context(results)

print("FORMATTED CONTEXT:")
print(context)