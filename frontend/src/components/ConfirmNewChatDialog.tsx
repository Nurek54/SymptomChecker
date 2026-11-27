"use client";

import { useEffect, useRef } from "react";

type Props = {
    open: boolean;
    /** Logged-in users keep the conversation in history, guests lose it */
    savedInHistory: boolean;
    onConfirm: () => void;
    onCancel: () => void;
};

export default function ConfirmNewChatDialog({ open, savedInHistory, onConfirm, onCancel }: Props) {
    const confirmRef = useRef<HTMLButtonElement>(null);

    useEffect(() => {
        if (!open) return;
        const prev = document.activeElement as HTMLElement | null;
        requestAnimationFrame(() => confirmRef.current?.focus());
        const onKey = (e: KeyboardEvent) => {
            if (e.key === "Escape") onCancel();
        };
        window.addEventListener("keydown", onKey);
        return () => {
            window.removeEventListener("keydown", onKey);
            prev?.focus?.();
        };
    }, [open, onCancel]);

    if (!open) return null;

    return (
        <div className="fixed inset-0 z-[60] flex items-center justify-center p-4">
            <div className="absolute inset-0 bg-black/40 backdrop-blur-[2px]" onClick={onCancel} aria-hidden />
            <div
                role="alertdialog"
                aria-modal="true"
                aria-labelledby="new-chat-title"
                aria-describedby="new-chat-desc"
                className="relative w-full max-w-sm rounded-2xl border border-base bg-card p-5 shadow-xl"
            >
                <h2 id="new-chat-title" className="text-base font-semibold">
                    Zacząć nową rozmowę?
                </h2>
                <p id="new-chat-desc" className="mt-2 text-sm text-muted">
                    {savedInHistory
                        ? "Obecna rozmowa zniknie z ekranu, ale zostanie w historii czatów."
                        : "Obecna rozmowa zniknie z ekranu. W trybie gościa nie jest zapisywana w historii."}
                </p>
                <div className="mt-5 flex justify-end gap-2">
                    <button
                        onClick={onCancel}
                        className="rounded-xl border border-base bg-input px-4 py-2 text-sm transition hover:bg-card focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-neutral-300"
                    >
                        Anuluj
                    </button>
                    <button
                        ref={confirmRef}
                        onClick={onConfirm}
                        className="btn-primary rounded-xl px-4 py-2 text-sm font-medium shadow-sm transition hover:shadow-md focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-neutral-300"
                    >
                        Nowa rozmowa
                    </button>
                </div>
            </div>
        </div>
    );
}
