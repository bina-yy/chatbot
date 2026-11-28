"""Deliver downloads in the visitor's session without a shared media URL."""

from base64 import b64encode

import streamlit as st


_download_link = st.components.v2.component(
    "openhand_private_download",
    html='<a></a>',
    css="""
        a {
            box-sizing: border-box;
            min-height: 2.75rem;
            padding: .5rem .875rem;
            display: flex;
            align-items: center;
            justify-content: center;
            border: 1px solid #808896;
            border-radius: .4375rem;
            background: #fff;
            color: var(--st-text-color, #18181b);
            font: inherit;
            line-height: 1.4;
            text-align: center;
            text-decoration: none;
        }
        a[href]:hover {
            background: #f5f6f8;
            color: var(--st-primary-color, #2559b8);
            border-color: currentColor;
        }
        a:focus-visible {
            outline: 3px solid var(--st-primary-color, #2559b8);
            outline-offset: 2px;
        }
        a[aria-disabled="true"] {
            background: transparent;
            border-color: var(--st-border-color, #dadde3);
            color: #52525b;
        }
        @media (forced-colors: active) {
            a:focus-visible { outline-color: Highlight; }
        }
    """,
    js="""
        export default function ({ data, parentElement }) {
            const link = parentElement.querySelector("a");
            link.textContent = data.label;
            if (data.content) {
                link.href = "data:text/plain;charset=utf-8;base64," + data.content;
                link.download = data.filename;
                link.removeAttribute("aria-disabled");
            } else {
                link.removeAttribute("href");
                link.removeAttribute("download");
                link.setAttribute("aria-disabled", "true");
            }
        }
    """,
)


def private_download(label: str, filename: str, content: str, *, key: str, stretch: bool = False) -> None:
    encoded = b64encode(content.encode("utf-8")).decode("ascii")
    _download_link(
        data={"label": label, "filename": filename, "content": encoded},
        key=key,
        width="stretch" if stretch else "content",
    )
