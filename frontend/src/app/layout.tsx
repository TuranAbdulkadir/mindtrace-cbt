import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "MindTrace CBT — Transparent Clinical AI Prototype",
  description:
    "Educational CBT & AI reflection prototype with multilingual crisis guardrails, ONNX distortion analysis, WHO/Beck clinical RAG, and voice dialogue.",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body className="min-h-screen antialiased">{children}</body>
    </html>
  );
}
