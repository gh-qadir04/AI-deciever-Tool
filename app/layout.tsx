import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "Forensic Image Cleaner",
  description: "Client-side & Python image metadata stripper, pixel cleaner, and fidelity checker.",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en">
      <body className="bg-slate-950 text-slate-100 antialiased">{children}</body>
    </html>
  );
}