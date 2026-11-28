# OpenHand AI

Making accessibility technology more accessible.

OpenHand AI is a WAICY 2026 LLM & AI Agent Track project. It uses what a visitor wants to do, their setup and any visual evidence they share to design personalized hands-free controls. Visitors can approve a proposed design, preview and download a compatible `.talon` file when the necessary syntax and prerequisites are known, troubleshoot existing controls and export the conversation. The app provides files for people to review and runs entirely as a web application.

## Run locally

Use Python 3.11 or newer. Create a virtual environment from the repository root.

```sh
python -m venv .venv
```

Activate it with `source .venv/bin/activate` on macOS or Linux, or `.\.venv\Scripts\Activate.ps1` in Windows PowerShell. Then install and run the app.

```sh
python -m pip install -r requirements.txt
python -m streamlit run streamlit_app.py
```

Configure the API before sending messages. The onboarding form is available before the API is configured.

## Use the existing Poe bot

Add these settings to `.streamlit/secrets.toml` locally or to the existing Streamlit Community Cloud app's secrets. The example file contains placeholders.

```toml
AI_BACKEND = "poe"
POE_API_KEY = "your-server-side-key"
POE_BOT_NAME = "YourExactBotHandle"
```

Get the server key from [Poe API keys](https://poe.com/api/keys). Use the exact handle of your own public prompt bot without `@` or a URL. Poe's OpenAI-compatible endpoint requires public bot visibility. The app sends the configured handle to `https://api.poe.com/v1/chat/completions` and charges compute points to the key owner's Poe account. Visitors use Streamlit without a Poe account or key. [External Application Guide](https://creator.poe.com/docs/external-applications/external-application-guide) · [OpenAI-compatible API](https://creator.poe.com/docs/external-applications/openai-compatible-api)

| Optional setting | Purpose |
| --- | --- |
| `POE_POINT_RESERVE` | Nonnegative integer, default `0`. Poe chat stops when the account balance is at or below this number. |
| `POE_DAILY_COMPLETIONS` | Positive integer, default `120`. Maximum completion attempts per server process in a rolling 24-hour window. |
| `POE_IMAGE_INPUT` | Defaults to `true`. Set to `false` if the selected bot cannot interpret images. |

Poe receives the visitor's request, relevant onboarding details, recent turns and any newly consented image. The app adds short instructions for proposal approval and `.talon` packaging. Poe is responsible for applying its hosted bot instructions and knowledge base. The local prompt and Talon index are used by the Gemini backend.

Poe documents inline images in chat completions, plus audio and video using `file` attachments with data URLs. Its official `fastapi-poe` library also supports uploading attachments. OpenHand uses inline images through the existing HTTP dependency. Audio and video upload controls are deferred pending bot-specific verification. [Poe attachment examples](https://creator.poe.com/docs/external-applications/openai-compatible-api#file-inputs) · [Poe Python attachment guide](https://creator.poe.com/docs/external-applications/external-application-guide)

### Verify the custom bot before public use

With an approved key and enough points, run these checks using the configured Streamlit app. Use fresh conversations to keep previous answers from influencing the results.

1. Send a request whose expected behavior depends on a distinctive rule in the custom bot's prompt. Compare the observed behavior with the same prompt in Poe.
2. In a fresh conversation, ask about a specific fact found only in a Talon reference attached to the Poe bot. Keep the fact out of the request and onboarding data. Compare the response with the source and the Poe UI. A successful chat response alone does not verify knowledge retrieval. Poe documents that its API skips UI-specific system prompts. [Chat completions reference](https://creator.poe.com/api-reference/createChatCompletion)
3. Send a non-sensitive image with a visible detail absent from the text. Confirm that the bot can identify it. Request a simple hands-free control proposal, use the approval button, then test both downloads.
4. To assess audio or video support later, send one short, non-sensitive sample at a time to the same bot through the official chat completions file format. Ask about a detail available only in the sample and compare with the original.

## Configure the Google Gemini API

Set `AI_BACKEND = "gemini"` to use the direct Gemini API. Existing setups with no `AI_BACKEND` setting continue to use Gemini.

1. Create a Gemini API key for the app's project in Google AI Studio after the project owner approves API use. Check billing eligibility for the selected model. [Gemini API keys](https://aistudio.google.com/docs/api-key) · [Model pricing](https://aistudio.google.com/docs/pricing)
2. For paid use, set a monthly project spend cap in AI Studio before enabling public access. Apply it in the project's **Spend** settings. [Gemini project spend caps](https://aistudio.google.com/docs/billing#project-spend-caps)
3. For local development, copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml` if the file is absent. Add the settings below to your local or hosted Streamlit secrets. Keep the real key out of Git and set an API restriction for the Generative Language API on the project's key.

| Setting | Purpose |
| --- | --- |
| `GEMINI_API_KEY` | Required. Server-side Gemini Developer API key. |
| `GEMINI_MODEL` | Defaults to `gemini-3.1-pro-preview`. Set to `gemini-3.1-flash-lite` for the lower-cost model. |
| `GEMINI_IMAGE_INPUT` | Optional. Defaults to `true` for these two models. Set to `false` to disable uploads. For another model, confirm structured output and image support before enabling uploads. |

Google documents text input, image input and structured JSON output for both models. The app uses the official `google-genai` SDK with the Gemini Developer API `v1beta` endpoint and sends consented images inline. The configured model serves chat and Talon generation. [Gemini 3.1 Pro Preview](https://aistudio.google.com/docs/models/gemini-3.1-pro-preview) · [Gemini 3.1 Flash-Lite](https://aistudio.google.com/docs/models/gemini-3.1-flash-lite)

## Update the existing Streamlit Community Cloud app

1. In your Streamlit Community Cloud workspace, find the existing app connected to `bina-yy/chatbot`, branch `main`, entrypoint `streamlit_app.py`. Keep that app and its URL. Community Cloud installs from `requirements.txt`. Python 3.11 is used for local development and the dependency set also resolves for Linux with Python 3.12.
2. Open the app's **Settings → Secrets**. Set `AI_BACKEND = "poe"`, `POE_API_KEY`, `POE_BOT_NAME`, a positive `POE_POINT_RESERVE`, and a `POE_DAILY_COMPLETIONS` value that fits your event budget. Use the exact public bot handle and the key of the Poe account paying for completions. [Streamlit app settings](https://docs.streamlit.io/deploy/streamlit-community-cloud/manage-your-app/app-settings)
3. After the owner approves the release, commit and push the reviewed files to `main`. Leave your real `.streamlit/secrets.toml` out of Git. Wait for the app to rebuild and confirm startup in **Manage app** logs. [Manage your app](https://docs.streamlit.io/deploy/streamlit-community-cloud/manage-your-app)
4. With approved credentials, run the Poe checks above. Check the audience's eligibility before enabling public access. Direct Gemini has restrictions on apps likely to be accessed by people under 18, which matters for WAICY. [Gemini API terms](https://aistudio.google.com/docs/terms#age-requirements) · [WAICY 2026](https://www.waicy.org/)
5. In **Settings → Sharing**, select **This app is public and searchable** for an eligible public rollout. Open the existing URL in a logged-out or private browser window and confirm a visitor can chat without an account or an API key. On desktop and mobile, verify keyboard focus, onboarding, consented image upload, approval and both downloaded files. Start a second independent browser session and confirm it opens with an empty conversation. [Share your app](https://docs.streamlit.io/deploy/streamlit-community-cloud/share-your-app)

## Local prompt and Talon references for Gemini

Place the finalized Poe instructions in `system_prompt.txt` at the repository root. The app reads that file for every request when it exists. This checkout came without it, so `default_system_prompt.txt` supplies provisional instructions. The app adds a short protocol for provider output and its approval workflow to either prompt.

Add the project's original Talon references under `knowledge_base/`, where the repository currently includes two summaries based on Talon's official documentation. The app reads UTF-8 TXT and Markdown and extracts text from PDF files with a text layer. Restart after changing the references to rebuild the index. Retrieval uses keyword matching and sends up to four excerpts of about 1,000 characters each. Source names, section titles and PDF page numbers appear when available. PDFs without selectable text, encrypted files, and documents over 15 MiB may be skipped. Indexing reads up to 250 pages per PDF.

## Inputs and file downloads

- Send text or a text message with one still JPEG, PNG or WebP attachment. Check the consent box for the message before submitting an image. Input accepts up to 5 MiB and 24 megapixels. The app corrects orientation, removes metadata and resizes the longest edge to at most 1,600 pixels. Verify small details or include them in the text.
- Update preferences from the sidebar. An approval applies to the latest proposal under the current profile. If preferences or the proposal change, ask for a new proposal before generating a file.
- Review the `.talon` preview before taking it into Talon. The app performs a basic format check. Model output can contain incorrect actions or assumptions about your Talon release, hardware or installed scripts. Some gestures, tracking controls and sound events require additional tools or scripts. The app supplies a download and leaves installation and testing to the user.
- The conversation text download includes successful exchanges, image markers, retrieved source names and approved files. Images themselves are omitted from the export.

## Privacy and cost

- The app keeps the profile, chat and resized images in Streamlit session memory. Image previews and downloads are sent through the active session. Starting a new conversation clears its chat and attachments, while retaining preferences and the request count. Refreshing or reconnecting may start a fresh session. Downloads are saved by the visitor's browser.
- The selected provider receives your message, relevant profile data, the last five exchanges and any newly consented image. Poe and its underlying AI providers process Poe requests. The Gemini backend can also send up to four local reference excerpts. Earlier images are kept for display in the session. Their textual discussion may still be sent in chat history. [Poe Privacy Policy](https://poe.com/privacy) · [Gemini API data terms](https://aistudio.google.com/docs/terms#unpaid-services)
- Each session allows 18 request attempts with a four-second cooldown. Each server process allows 12 starts per minute and three concurrent requests. The app requests at most 2,400 output tokens and makes one completion attempt per submission. Poe checks the balance and applies a rolling 24-hour completion limit before sending a request.
- Choose the Poe reserve and daily limit using the cost of several representative text and image requests. The reserve check occurs before the completion. In-flight requests and other uses of the account may spend points after that check. Anonymous visitors can start a new session, and process-wide limits reset on restart and apply separately to each replica. Monitor your point usage during the event. For Gemini, manage shared spend through the AI Studio project cap. [Poe Usage API](https://creator.poe.com/docs/resources/usage-api) · [Gemini billing](https://aistudio.google.com/docs/billing#project-spend-caps)

## Tests

```sh
python -m pip install -r requirements-dev.txt
python -m pytest
```

The automated suite mocks HTTP responses for both backends. It covers onboarding, chat, image consent and request encoding, history isolation, Talon approval and downloads, server-selected routing, compute point checks and service errors. Live checks of Poe bot behavior require approved credentials and consume compute points.
