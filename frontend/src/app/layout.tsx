import type { Metadata } from "next";
import { Newsreader, Plus_Jakarta_Sans } from "next/font/google";
import "./globals.css";

const jakarta = Plus_Jakarta_Sans({
  subsets: ["latin"],
  variable: "--font-sans",
  display: "swap",
});

const newsreader = Newsreader({
  subsets: ["latin"],
  variable: "--font-serif",
  display: "swap",
});

export const metadata: Metadata = {
  title: "MindTrace CBT — Clinical Psychology & AI Reflection Studio",
  description:
    "Stateless educational CBT & clinical psychology voice assistant grounded in 22 NIH/PMC studies, Beck CBT, DBT, ACT, Motivational Interviewing, and WHO PM+.",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en" className={`${jakarta.variable} ${newsreader.variable}`}>
      <body className="min-h-screen antialiased selection:bg-[#1F6E65]/20 selection:text-[#0F172A]">
        {children}
      </body>
    </html>
  );
}
