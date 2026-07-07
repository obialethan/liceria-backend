from dotenv import dotenv_values  # Import dotenv_values to load .env directly
from psycopg2.pool import ThreadedConnectionPool
from pydantic import BaseModel
from datetime import date
from typing import List, Dict, Optional
import json
import re
import traceback
import time

from fastapi import FastAPI, Query, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from google import genai
from google.genai import types

# Load environment variables from .env file
env_config = dotenv_values(".env")

# === Database Config ===
DB_CONFIG = {
    "host": env_config.get("DB_HOST"),
    "port": int(env_config.get("DB_PORT", 5432)),
    "dbname": env_config.get("DB_NAME"),
    "user": env_config.get("DB_USER"),
    "password": env_config.get("DB_PASSWORD"),
}

# Use a threaded connection pool for better concurrency
pool = ThreadedConnectionPool(
    minconn=1,
    maxconn=10,
    **DB_CONFIG
)

# === Models ===
class Paper(BaseModel):
    id: str
    title: str
    category: str
    category_code: Optional[str]
    published_date: date
    updated_date: Optional[date]
    authors: Optional[str]
    first_author: Optional[str]
    summary: Optional[str]
    summary_word_count: Optional[int]

# === FastAPI App ===
app = FastAPI(title="ArXiv Search API")


# TODO: Refactor before production
# === CORS Middleware ===
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allow all origins
    allow_credentials=True,
    allow_methods=["*"],  # Allow all HTTP methods
    allow_headers=["*"],  # Allow all headers
)

# === Helper Function to Query DB ===
def query_db(sql_query: str, params: tuple = ()) -> List[dict]:
    conn = pool.getconn()
    try:
        cur = conn.cursor()
        cur.execute(sql_query, params)
        cols    = [desc[0] for desc in cur.description]
        results = [dict(zip(cols, row)) for row in cur.fetchall()]
        cur.close()
        return results
    finally:
        pool.putconn(conn)         # Return the connection back to the pool to be reused


# === Endpoints ===
@app.get("/search", response_model=List[Paper])
def search_papers(
    keyword: Optional[str] = Query(None, description="Keyword in title or summary"),
    category: Optional[str] = Query(None),
    first_author: Optional[str] = Query(None),
    start_date: Optional[date] = Query(None),
    end_date: Optional[date] = Query(None),
    page: int = Query(1, ge=1, description="Page number, 1-indexed (10 results/page)"),
    sort_by_date: Optional[str] = Query(
        None,
        description="Sort by published_date. Options: 'asc' for ascending, 'desc' for descending",
    ),
):
    limit = 10
    offset = (page - 1) * limit

    filters = []
    params: List = []

    # optional filters
    if category:
        filters.append("category = %s")
        params.append(category)
    if first_author:
        filters.append("first_author ILIKE %s")
        params.append(f"%{first_author}%")
    if start_date:
        filters.append("published_date >= %s")
        params.append(start_date)
    if end_date:
        filters.append("published_date <= %s")
        params.append(end_date)

    if keyword:
        filters.insert(
            0,
            "fts_vector @@ plainto_tsquery('english', %s)"
        )
        params.insert(0, keyword)

    where_clause = "WHERE " + " AND ".join(filters) if filters else ""

    # rank only if keyword; else default zero
    rank_expr = (
        "ts_rank(fts_vector, plainto_tsquery('english', %s)) AS rank"
        if keyword else
        "0 AS rank"
    )
    if keyword:
        params.insert(1, keyword)  # second occurrence for ranking

    # build ORDER BY
    order_parts = ["rank DESC"]
    # if sort_by_date == "asc":
    #     order_parts.append("published_date ASC")
    # elif sort_by_date == "desc":
    #     order_parts.append("published_date DESC")
    order_parts.append("title ASC")
    order_clause = "ORDER BY " + ", ".join(order_parts)


    if sort_by_date == "asc":
        order_clause = "ORDER BY published_date ASC"
        print("sort_by_date: asc")
    elif sort_by_date == "desc":
        order_clause = "ORDER BY published_date DESC"
        print("sort_by_date: desc")

    sql_query = f"""
        SELECT *, {rank_expr}
          FROM arxiv_papers
        {where_clause}
        {order_clause}
        LIMIT %s OFFSET %s
    """

    params.extend([limit, offset])
    return query_db(sql_query, tuple(params))

@app.get("/paper/{paper_id}", response_model=Paper)
def get_paper_by_id(paper_id: str):
    sql = "SELECT * FROM arxiv_papers WHERE id = %s"
    results = query_db(sql, (paper_id,))
    if not results:
        raise HTTPException(status_code=404, detail="Paper not found")
    return results[0]

@app.get("/categories", response_model=List[Dict[str, str]])
def list_categories(
    count: bool = Query(False, description="Include number of papers per category"),
    sort: bool = Query(False, description="Sort categories by paper count (desc) if included")
):
    if count:
        sql = """
        SELECT category, COUNT(*) as paper_count
        FROM arxiv_papers
        GROUP BY category
        ORDER BY {order}
        """.format(order="paper_count DESC" if sort else "category ASC")
    else:
        sql = """
        SELECT DISTINCT category
        FROM arxiv_papers
        ORDER BY category ASC
        """
    return query_db(sql)

@app.get("/authors", response_model=List[Dict[str, str]])
def list_authors(
    count: bool = Query(False, description="Include number of papers per author"),
    sort: bool = Query(False, description="Sort authors by paper count (desc) if included"),
    page: int = Query(1, ge=1, description="Page number, 1-indexed (10 results/page)")
):
    limit = 10
    offset = (page - 1) * limit

    if count:
        sql = """
        SELECT first_author, COUNT(*) as paper_count
        FROM arxiv_papers
        GROUP BY first_author
        ORDER BY {order}
        LIMIT %s OFFSET %s
        """.format(order="paper_count DESC" if sort else "first_author ASC")
    else:
        sql = """
        SELECT DISTINCT first_author
        FROM arxiv_papers
        ORDER BY first_author ASC
        LIMIT %s OFFSET %s
        """
    
    # Pass limit and offset as query parameters
    return query_db(sql, (limit, offset))

client = genai.Client(api_key=env_config.get("GEMINI_API_KEY"))

@app.get(
    "/suggest-top10-titles",
    response_model=List[Dict[str, str]],
    summary="Suggest the 3 most relevant paper titles for a keyword using GenAI",
)
def suggest_top10_titles(
    keyword: str = Query(..., description="Search keyword to base suggestions on")
) -> List[Dict[str, str]]:
    # 1) Fetch top-100 candidates by full-text rank
    sql = """
    SELECT title, summary, id
      FROM arxiv_papers
     WHERE fts_vector @@ plainto_tsquery('english', %s)
     ORDER BY ts_rank(fts_vector, plainto_tsquery('english', %s)) DESC
     LIMIT 100;
    """
    try:
        papers = query_db(sql, (keyword, keyword))
    except Exception as e:
        print(f"Error querying database: {e}")
        return []

    # 2) Build the input content for GenAI
    content_lines = [
        f"\nProcess the following list of results based on the user's search query: “{keyword}”. "
    ]

    for idx, p in enumerate(papers, start=1):
        summary = (p["summary"] or "").replace("\n", " ")
        content_lines.append(f"{idx}. - {p['id']} - {p['title']} - {summary}...")
    content = "\n".join(content_lines)

    print("content: ", content)

    # 3) Ask the model via GenAI
    # Step 1: Define the system instruction
    system_instruction = (
        "You are an academic search assistant. You will be provided a list of results, "
        "ranked already in relevance through hybrid search. Relevance is defined as the "
        "most relevant to the user's search query."
        "The enumeration is formatted as \"#. - id - title - summary\", separated by \"...\". "
        "With a given set of results, improve the order of relevancy. "
        "Within your response, the short summary tag is your explanation (one sentence long) as to why this title is relevant. "
        "The year tag is the extracted from the year of publication. "
        "The separate object with a summary tag is a short explanation of the overall relevance of the list. "
        "As such, your response will only be an array object consisting of 11 items: returning the top 10 papers, and the separate object with a summary tag. "
        "Use the following object schema as output: " \
        "{'title': str, 'id': str, 'year': int, 'short_summary': str, }, {'summary': str, }."
    )

    # Step 2: Create the configuration for the GenAI model
    config = types.GenerateContentConfig(
        system_instruction=system_instruction
    )

    input_total_tokens = client.models.count_tokens(
        model="gemini-2.0-flash",
        contents=[system_instruction + content],
    )

    print("input_total_tokens: ", input_total_tokens.total_tokens)

    # Step 3: Generate content using the GenAI client
    start_time = time.time()
    response = client.models.generate_content(
        model="gemini-2.0-flash",
        config=config,
        contents=[content]
    )
    end_time = time.time()

    print(f"Time taken to get response: {end_time - start_time:.2f} seconds")

    output_total_tokens = client.models.count_tokens(
        model="gemini-2.0-flash",
        contents=response,
    )

    print("output_total_tokens: ", output_total_tokens.total_tokens)
    print("total_tokens: ", input_total_tokens.total_tokens + output_total_tokens.total_tokens)

    raw_text = response.text.strip()

    # Strip Markdown code block markers (e.g., ```json ... ```)
    if raw_text.startswith("```json"):
        raw_text = raw_text[len("```json"):].strip()
    if raw_text.startswith("```"):
        raw_text = raw_text[len("```"):].strip()
    # if raw_text.startswith("["):
    #     raw_text = raw_text[len("["):].strip()
    if raw_text.endswith("```"):
        raw_text = raw_text[:-len("```")].strip()
    # if raw_text.endswith("]"):
    #     raw_text = raw_text[:-len("]")].strip()

    # At this point, raw_text should contain a valid JSON array: [ { ... }, ... ]
    try:
        raw_text = clean_raw_json(raw_text)
        data = json.loads(raw_text)
        titles = [
            {
                "title": item["title"],
                "id": item["id"],
                "short_summary": item["short_summary"]
            }
            for item in data[:-1]  # All items except the last one which contains the overall summary
        ]
        
        # Add the overall summary if present in the last item
        if data and isinstance(data[-1], dict) and "summary" in data[-1]:
            summary = data[-1]["summary"]
            titles.append({"summary": summary})

        # Log the type and content of the titles for debugging
        print(f"Titles type: {type(titles)}")
        print(f"Titles content: {titles}")
    except json.JSONDecodeError as e:
        print(f"Error decoding JSON: {e}")
        print(f"Raw response: {repr(raw_text)}")
        print("Traceback:")
        traceback.print_exc()
        
        raise HTTPException(status_code=500, detail="Failed to parse GenAI response")
    except KeyError as e:
        print(f"Missing expected key in response: {e}")
        raise HTTPException(status_code=500, detail="Invalid response format from GenAI")

    return titles

@app.post(
    "/suggest-top10-from-input",
    response_model=List[Dict[str, str]],
    summary="Suggest top 10 relevant paper titles based on user's research input and original search query using GenAI",
)
def suggest_top10_from_input(
    user_input: str = Query(..., description="Full research input including title and description"),
    search_query: str = Query(..., description="User's original search query")
) -> List[Dict[str, str]]:
    import time
    import json
    import traceback

    total_tokens_used = 0

    # Step 1: Extract title and description
    extract_prompt = (
        "You will be given a user's research input combining the title and a description, along with their original search query. "
        "Extract the title and a separate short description from the input text (not the query). "
        "Return as JSON like this: {\"title\": str, \"description\": str}.\n\n"
        f"Original search query: \"{search_query}\"\n\n"
        f"Input:\n{user_input}"
    )

    extract_tokens = client.models.count_tokens(
        model="gemini-2.0-flash",
        contents=[extract_prompt]
    ).total_tokens
    total_tokens_used += extract_tokens

    start_time = time.time()
    extract_response = client.models.generate_content(
        model="gemini-2.0-flash",
        contents=[extract_prompt]
    )
    print(f"🕒 Extract title/desc: {time.time() - start_time:.2f}s | Tokens: {extract_tokens}")

    try:
        parsed_input = json.loads(clean_raw_json(extract_response.text))
        title = parsed_input["title"]
        description = parsed_input["description"]
    except Exception:
        raise HTTPException(status_code=400, detail="Could not extract title and description from input.")

    # Step 2: Extract 3 themes
    theme_prompt = (
        "Given the following research title, description, and the user's original search query, "
        "extract exactly three high-quality research themes (keywords).\n\n"
        f"Title: {title}\nDescription: {description}\nOriginal query: {search_query}\n\n"
        "Return a JSON array like [\"theme1\", \"theme2\", \"theme3\"]"
    )

    theme_tokens = client.models.count_tokens(
        model="gemini-2.0-flash",
        contents=[theme_prompt]
    ).total_tokens
    total_tokens_used += theme_tokens

    start_time = time.time()
    theme_response = client.models.generate_content(
        model="gemini-2.0-flash",
        contents=[theme_prompt]
    )
    print(f"🕒 Extract themes: {time.time() - start_time:.2f}s | Tokens: {theme_tokens}")

    try:
        themes = json.loads(clean_raw_json(theme_response.text))
        if not isinstance(themes, list) or len(themes) != 3:
            raise ValueError("Expected a list of 3 themes")
    except Exception:
        raise HTTPException(status_code=500, detail="Failed to extract themes from GenAI")

    print("✅ Extracted themes:", themes)

    # Step 3: Query top-100 papers per theme
    sql = """
    SELECT title, summary, id
      FROM arxiv_papers
     WHERE fts_vector @@ plainto_tsquery('english', %s)
     ORDER BY ts_rank(fts_vector, plainto_tsquery('english', %s)) DESC
     LIMIT 100;
    """
    all_papers = []
    seen_ids = set()
    for theme in themes:
        try:
            papers = query_db(sql, (theme, theme))
            for p in papers:
                if p['id'] not in seen_ids:
                    seen_ids.add(p['id'])
                    all_papers.append(p)
        except Exception as e:
            print(f"Error querying DB for theme '{theme}': {e}")

    # Step 4: Rank top 10 using GenAI
    content_lines = [
        f"The user's original query was: \"{search_query}\"",
        f"Title of their research: \"{title}\"",
        f"Description: {description}",
        "\nBelow are candidate papers:"
    ]
    for idx, p in enumerate(all_papers[:300], start=1):
        summary = (p["summary"] or "").replace("\n", " ")
        content_lines.append(f"{idx}. - {p['id']} - {p['title']} - {summary}...")
    content = "\n".join(content_lines)

    system_instruction = (
        "You are an academic search assistant. You will be given a user research title, description, and original search query. "
        "A set of 300 papers follows. Your task is to re-rank them and return the top 10 papers in terms of their relevance to the user’s research intent. "
        "Format of each entry: \"#. - id - title - summary\".\n\n"
        "Return a JSON array of exactly 11 objects: the best 10 papers as:\n"
        "{\"title\": str, \"id\": str, \"year\": int, \"short_summary\": str},\n"
        "And one final object: {\"summary\": str} — a 1-sentence explanation of why these 10 were selected."
    )

    final_input_tokens = client.models.count_tokens(
        model="gemini-2.0-flash",
        contents=[system_instruction + content]
    ).total_tokens
    total_tokens_used += final_input_tokens

    config = types.GenerateContentConfig(system_instruction=system_instruction)

    start_time = time.time()
    response = client.models.generate_content(
        model="gemini-2.0-flash",
        config=config,
        contents=[content]
    )
    print(f"🕒 Final ranking: {time.time() - start_time:.2f}s | Tokens: {final_input_tokens}")

    try:
        data = json.loads(clean_raw_json(response.text))
        titles = [
            {
                "title": item["title"],
                "id": item["id"],
                "short_summary": item["short_summary"]
            }
            for item in data[:-1]
        ]
        if data and isinstance(data[-1], dict) and "summary" in data[-1]:
            titles.append({"summary": data[-1]["summary"]})
    except Exception:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail="Failed to parse AI response")

    print(f"✅ Total tokens used: {total_tokens_used}")
    return titles

@app.get(
    "/suggest-query",
    response_model=str,
    summary="Suggest an improved search query for traditional search engines using GenAI",
)
def suggest_query(
    keyword: str = Query(..., description="User's raw search query")
) -> str:
    # 1) Prompt engineering
    system_instruction = (
        "You are a search optimization assistant. Given a user's raw search query, "
        "you must return an improved version of the query that is more effective for traditional search engines like Google. "
        "If the query is already good, return it unchanged. Return only the improved query string, no explanation or formatting. "
        "If the query is incomprehensible, return \"I'm not sure what you're looking for. Please enter a clearer research topic or key terms in the search bar so I can help you find relevant papers.\""
    )

    content = f"User query: {keyword}\nImproved query:"

    # 2) Token count (optional, for observability)
    input_total_tokens = client.models.count_tokens(
        model="gemini-2.0-flash",
        contents=[system_instruction + content],
    )
    print("input_total_tokens: ", input_total_tokens.total_tokens)

    # 3) Generate with Gemini
    try:
        start_time = time.time()
        response = client.models.generate_content(
            model="gemini-2.0-flash",
            config=types.GenerateContentConfig(system_instruction=system_instruction),
            contents=[content]
        )
        end_time = time.time()

        print(f"Time taken: {end_time - start_time:.2f}s")

        output_total_tokens = client.models.count_tokens(
            model="gemini-2.0-flash", contents=response
        )
        print("output_total_tokens:", output_total_tokens.total_tokens)

        # Clean output
        result = clean_raw_json(response.text.strip())

        return result

    except Exception as e:
        print(f"Error generating suggestion: {e}")
        traceback.print_exc()
        raise HTTPException(status_code=500, detail="Failed to generate improved query")

def clean_raw_json(raw_text: str) -> str:
    # Remove newlines
    raw_text = raw_text.replace("\n", " ")

    # 1. Strip Markdown code block markers
    if raw_text.startswith("```json"):
        raw_text = raw_text[len("```json"):].strip()
    if raw_text.startswith("```"):
        raw_text = raw_text[len("```"):].strip()
    if raw_text.endswith("```"):
        raw_text = raw_text[:-len("```")].strip()
    
    # 2. Fix common formatting issues:
    
    # 2a. Remove trailing commas before } or ]
    raw_text = re.sub(r',(\s*[}\]])', r'\1', raw_text)

    # 2b. Replace single quotes with double quotes (optional; risky for natural language)
    # raw_text = raw_text.replace("'", '"')  # Uncomment with caution
    
    # 2c. Remove extraneous outer brackets if the entire block is wrapped (optional)
    if raw_text.startswith('[') and raw_text.endswith(']'):
        try:
            # Try parsing to validate before modifying
            json.loads(raw_text)
        except json.JSONDecodeError:
            pass  # Let it continue, might be partially malformed
        else:
            return raw_text  # It's fine

    return raw_text

