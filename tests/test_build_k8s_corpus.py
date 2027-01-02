"""Tests for the Kubernetes corpus builder's offline helpers."""
from __future__ import annotations

from eval.build_k8s_corpus import clean, output_name

_PAGE = """---
title: "Ingress"
weight: 30
---
<!-- overview -->
A {{< glossary_tooltip term_id="ingress-controller" >}} routes traffic to a
{{< glossary_tooltip text="Service" term_id="service" >}}.

## Rules {#ingress-rules}

{{< note >}}
TLS is optional.
{{< /note >}}

See [path types](/docs/x/#path-types) ![diagram](/images/a.svg).
{{< mermaid >}}
graph LR
{{< /mermaid >}}

## {{% heading "whatsnext" %}}
"""


def test_clean_keeps_text_and_drops_website_markup():
    text = clean(_PAGE)
    assert text.startswith("# Ingress\n\n")
    assert "A ingress controller routes traffic to a\nService." in text
    assert "## Rules\n" in text
    assert "TLS is optional." in text
    assert "See path types ." in text
    assert "## What's next" in text
    for leftover in ("{{", "<!--", "weight:", "graph LR", "/docs/", "{#"):
        assert leftover not in text


def test_output_names_are_unique_for_index_pages():
    base = "content/en/docs/concepts/"
    assert output_name(base + "storage/_index.md") == "storage.md"
    assert output_name(base + "workloads/pods/_index.md") == "workloads-pods.md"
    assert output_name(base + "workloads/pods/probes.md") == "workloads-pods-probes.md"
