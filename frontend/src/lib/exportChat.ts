import type { ChatMessage, TopDiagUI } from "@/lib/types";

export type ChatExportInput = {
    messages: ChatMessage[];
    symptoms: string[];
    top: TopDiagUI[] | null;
    /** Canonical symptom name -> Polish label; unknown names fall back to readable words */
    symptomLabels?: Map<string, string>;
    now?: Date;
};

const DISCLAIMER = "To narzędzie ma charakter edukacyjny i nie zastępuje porady medycznej.";

function pad(n: number): string {
    return String(n).padStart(2, "0");
}

function dateTime(d: Date): string {
    return `${pad(d.getDate())}.${pad(d.getMonth() + 1)}.${d.getFullYear()} ${pad(d.getHours())}:${pad(d.getMinutes())}`;
}

function time(iso: string): string {
    const d = new Date(iso);
    return Number.isNaN(d.getTime()) ? "--:--" : `${pad(d.getHours())}:${pad(d.getMinutes())}`;
}

/** Plain-text transcript of a conversation with its symptoms and Top-3. */
export function buildChatExport({ messages, symptoms, top, symptomLabels, now = new Date() }: ChatExportInput): string {
    const label = (s: string) => symptomLabels?.get(s.toLowerCase()) ?? s.replace(/_/g, " ");
    const lines: string[] = ["SymptomChecker: zapis rozmowy", `Data: ${dateTime(now)}`, ""];

    lines.push(`Rozpoznane objawy: ${symptoms.length ? symptoms.map(label).join(", ") : "brak"}`);
    if (top?.length) {
        lines.push("Najbardziej prawdopodobne przyczyny:");
        top.forEach((d, i) => {
            lines.push(`${i + 1}. ${d.diagnosis_pl || d.diagnosis_en} (${Math.round(d.probability * 100)}%)`);
        });
    }

    lines.push("", "Rozmowa:");
    for (const m of messages) {
        const who = m.role === "user" ? "Ty" : "Asystent";
        lines.push(`[${time(m.createdAt)}] ${who}: ${m.content.trim()}`, "");
    }

    lines.push(DISCLAIMER, "");
    return lines.join("\n");
}

export function exportFileName(now = new Date()): string {
    return `symptomchecker-rozmowa-${now.getFullYear()}-${pad(now.getMonth() + 1)}-${pad(now.getDate())}-${pad(now.getHours())}${pad(now.getMinutes())}.txt`;
}

/** Saves text as a UTF-8 file (BOM so older Windows editors show Polish letters correctly). */
export function downloadText(fileName: string, text: string): void {
    const blob = new Blob(["﻿" + text], { type: "text/plain;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = fileName;
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
}
