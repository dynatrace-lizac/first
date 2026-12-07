import logging

from flask import Flask, jsonify, render_template, request
from openai import APIError, OpenAI

logger = logging.getLogger(__name__)
logging.basicConfig(filename="example.log", encoding="utf-8", level=logging.INFO)
logger.setLevel(logging.DEBUG)

client = OpenAI(
    base_url="http://127.0.0.1:8336/v3",
    api_key="not-needed",
)

MAX_PROMPT_LENGTH = 10_000
MAX_REQUEST_BODY = MAX_PROMPT_LENGTH * 12 + 1_000

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_REQUEST_BODY


def get_completion(prompt: str) -> str:
    logger.debug("Processing LLM prompt: prompt_chars=%d", len(prompt))
    logger.debug("Sending completion request: model=gemma4-e4b-ov")
    completion = client.chat.completions.create(
        model="gemma4-e4b-ov",
        messages=[
            {"role": "system", "content": "You are a helpful, concise assistant."},
            {"role": "user", "content": prompt},
        ],
        max_tokens=1000,
    )
    answer = completion.choices[0].message.content or ""
    logger.debug("LLM response complete: response_chars=%d", len(answer))
    return answer


def prompt_error(prompt: str, error: str, status: int):
    if request.headers.get("X-Requested-With") == "XMLHttpRequest":
        return jsonify(error=error), status
    return (
        render_template(
            "index.html",
            max_prompt_length=MAX_PROMPT_LENGTH,
            prompt=prompt,
            error=error,
        ),
        status,
    )


@app.get("/")
def index():
    return render_template("index.html", max_prompt_length=MAX_PROMPT_LENGTH)


@app.post("/")
def submit_prompt():
    prompt = request.form.get("prompt", "").strip()
    if not prompt:
        return prompt_error("", "Please enter a prompt.", 400)
    if len(prompt) > MAX_PROMPT_LENGTH:
        return prompt_error(
            prompt[:MAX_PROMPT_LENGTH],
            "Prompt is too long.",
            413,
        )

    try:
        answer = get_completion(prompt)
    except APIError:
        logger.exception("Local model request failed")
        return prompt_error(
            prompt,
            "The local model request failed. Check that the inference server at "
            "127.0.0.1:8336 is running and the gemma4-e4b-ov model is available.",
            502,
        )
    if request.headers.get("X-Requested-With") == "XMLHttpRequest":
        return jsonify(response=answer)
    return render_template(
        "index.html",
        max_prompt_length=MAX_PROMPT_LENGTH,
        prompt=prompt,
        response=answer,
    )


@app.errorhandler(413)
def request_too_large(_error):
    if request.headers.get("X-Requested-With") == "XMLHttpRequest":
        return jsonify(error="Request body is too large."), 413
    return (
        render_template(
            "index.html",
            max_prompt_length=MAX_PROMPT_LENGTH,
            error="Request body is too large.",
        ),
        413,
    )


if __name__ == "__main__":
    host = "127.0.0.1"
    port = 8000
    logger.info("Starting chat server at http://%s:%s", host, port)
    print(f"Open http://{host}:{port} in your browser")
    app.run(host=host, port=port)
