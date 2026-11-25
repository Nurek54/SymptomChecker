import { describe, it, expect } from "vitest";
import { buildChatExport, exportFileName } from "@/lib/exportChat";

describe("buildChatExport", () => {
    const now = new Date(2026, 10, 20, 19, 5);

    it("lists Polish symptom names, Top-3 with percentages and the whole conversation", () => {
        const text = buildChatExport({
            now,
            messages: [
                { role: "assistant", content: "Cześć! Opisz proszę swoje objawy…", createdAt: new Date(2026, 10, 20, 19, 0).toISOString() },
                { role: "user", content: "Mam gorączkę i boli mnie gardło ", createdAt: new Date(2026, 10, 20, 19, 1).toISOString() },
            ],
            symptoms: ["fever", "sore_throat", "swollen_lymph_nodes"],
            top: [
                { diagnosis_en: "strep_throat", diagnosis_pl: "Angina paciorkowcowa", probability: 0.543 },
                { diagnosis_en: "tonsillitis", diagnosis_pl: null, probability: 0.18 },
            ],
            symptomLabels: new Map([["fever", "gorączka"], ["sore_throat", "ból gardła"]]),
        });

        expect(text).toContain("Data: 20.11.2026 19:05");
        expect(text).toContain("Rozpoznane objawy: gorączka, ból gardła, swollen lymph nodes");
        expect(text).toContain("1. Angina paciorkowcowa (54%)");
        expect(text).toContain("2. tonsillitis (18%)");
        expect(text).toContain("[19:01] Ty: Mam gorączkę i boli mnie gardło\n");
        expect(text).toContain("[19:00] Asystent: Cześć!");
        expect(text).toContain("nie zastępuje porady medycznej");
    });

    it("works without symptoms or Top-3", () => {
        const text = buildChatExport({ now, messages: [], symptoms: [], top: null });
        expect(text).toContain("Rozpoznane objawy: brak");
        expect(text).not.toContain("Najbardziej prawdopodobne");
    });

    it("builds a dated file name", () => {
        expect(exportFileName(now)).toBe("symptomchecker-rozmowa-2026-11-20-1905.txt");
    });
});
