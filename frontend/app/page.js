"use client";

import { useState, useRef, useEffect, useCallback } from "react";
import Image from "next/image";
import styles from "./page.module.css";

const API_BASE = process.env.NEXT_PUBLIC_API_BASE || "http://localhost:8000";

const SUGGESTIONS = [
  "What is the dress code policy?",
  "What is the syllabus for CSE211?",
  "Tell me about placement policies",
  "What are the library rules?",
  "How does semester exchange work?",
  "What academic benefits are offered?",
];

// Cap on how many chat sessions we keep in localStorage.
const MAX_SESSIONS = 50;

// Collision-free id generator (falls back when crypto.randomUUID is unavailable).
const genId = () =>
  typeof crypto !== "undefined" && crypto.randomUUID
    ? crypto.randomUUID()
    : `${Date.now()}-${Math.random().toString(36).slice(2)}`;

export default function Home() {
  const [chatSessions, setChatSessions] = useState([]);
  const [activeChatId, setActiveChatId] = useState(null);
  const [messages, setMessages] = useState([]);
  const [input, setInput] = useState("");
  const [isLoading, setIsLoading] = useState(false);
  const messagesEndRef = useRef(null);
  const textareaRef = useRef(null);
  const abortRef = useRef(null);

  // Abort any in-flight request when the component unmounts.
  useEffect(() => () => abortRef.current?.abort(), []);

  // Wake up Render free-tier backend on page load while the user reads/types.
  useEffect(() => {
    fetch(`${API_BASE}/api/health`).catch(() => {});
  }, []);

  // Load chat sessions from localStorage on mount
  useEffect(() => {
    try {
      const saved = localStorage.getItem("lpuassist_chats");
      if (saved) {
        setChatSessions(JSON.parse(saved));
      }
    } catch (e) {
      console.error("Failed to load chat history:", e);
    }
  }, []);

  // Save chat sessions to localStorage whenever they change
  useEffect(() => {
    try {
      localStorage.setItem("lpuassist_chats", JSON.stringify(chatSessions));
    } catch (e) {
      console.error("Failed to save chat history:", e);
    }
  }, [chatSessions]);

  // Persist active chat messages into sessions list
  useEffect(() => {
    if (activeChatId && messages.length > 0) {
      setChatSessions((prev) => {
        const idx = prev.findIndex((s) => s.id === activeChatId);
        const updated = {
          id: activeChatId,
          title: messages[0]?.content?.slice(0, 40) || "New chat",
          messages,
          updatedAt: Date.now(),
        };
        if (idx >= 0) {
          const copy = [...prev];
          copy[idx] = updated;
          return copy;
        }
        return [updated, ...prev].slice(0, MAX_SESSIONS);
      });
    }
  }, [messages, activeChatId]);

  const scrollToBottom = useCallback(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, []);

  useEffect(() => { scrollToBottom(); }, [messages, scrollToBottom]);

  useEffect(() => {
    const ta = textareaRef.current;
    if (ta) {
      ta.style.height = "auto";
      ta.style.height = Math.min(ta.scrollHeight, 160) + "px";
    }
  }, [input]);

  const sendMessage = async (text) => {
    const question = (text || input).trim();
    if (!question || isLoading) return;

    // Create a new session if none is active
    if (!activeChatId) {
      setActiveChatId(genId());
    }

    setMessages((prev) => [...prev, { role: "user", content: question, id: genId() }]);
    setInput("");

    if (question.length < 3) {
      setMessages((prev) => [
        ...prev,
        {
          role: "assistant",
          content: "Please enter a question of at least 3 characters.",
          isError: true,
          id: genId(),
        },
      ]);
      return;
    }

    setIsLoading(true);

    // Prior turns (exclude errors) give the backend follow-up context.
    const history = messages
      .filter((m) => !m.isError)
      .map((m) => ({ role: m.role, content: m.content }))
      .slice(-8);

    // Cancel any previous in-flight request before starting a new one.
    abortRef.current?.abort();
    const controller = new AbortController();
    abortRef.current = controller;

    const assistantMsgId = genId();
    let streamedContent = "";
    let sources = [];
    let searchQuery = null;
    let timing = null;

    try {
      // 1. Try real-time streaming endpoint first
      const res = await fetch(`${API_BASE}/api/query/stream`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question, history }),
        signal: controller.signal,
      });

      if (res.ok && res.body) {
        // Create initial streaming assistant placeholder
        setMessages((prev) => [
          ...prev,
          {
            role: "assistant",
            content: "",
            isStreaming: true,
            sources: [],
            id: assistantMsgId,
          },
        ]);

        const reader = res.body.getReader();
        const decoder = new TextDecoder("utf-8");
        let buffer = "";

        while (true) {
          const { done, value } = await reader.read();
          if (done) break;
          buffer += decoder.decode(value, { stream: true });
          const blocks = buffer.split("\n\n");
          buffer = blocks.pop(); // keep uncompleted tail

          for (const block of blocks) {
            if (!block.trim()) continue;
            const eventMatch = block.match(/^event:\s*(\w+)/m);
            const dataMatch = block.match(/^data:\s*([\s\S]*)$/m);
            if (!dataMatch) continue;
            const eventType = eventMatch ? eventMatch[1] : "token";
            const dataStr = dataMatch[1].trim();

            if (eventType === "metadata") {
              try {
                const meta = JSON.parse(dataStr);
                sources = meta.sources || [];
                searchQuery = meta.search_query || null;
              } catch (e) {}
            } else if (eventType === "token") {
              try {
                const parsed = JSON.parse(dataStr);
                streamedContent += parsed.token || "";
              } catch (e) {
                streamedContent += dataStr;
              }
              setMessages((prev) =>
                prev.map((m) =>
                  m.id === assistantMsgId
                    ? { ...m, content: streamedContent, sources, searchQuery }
                    : m
                )
              );
            } else if (eventType === "done") {
              try {
                const doneObj = JSON.parse(dataStr);
                timing = doneObj.timing || null;
              } catch (e) {}
            } else if (eventType === "error") {
              throw new Error(dataStr || "Streaming query failed");
            }
          }
        }

        if (!streamedContent) {
          throw new Error("Empty response from server");
        }

        // Finalize streaming message
        setMessages((prev) =>
          prev.map((m) =>
            m.id === assistantMsgId
              ? { ...m, content: streamedContent, isStreaming: false, sources, searchQuery, timing }
              : m
          )
        );
      } else {
        // Fallback to standard endpoint
        const standardRes = await fetch(`${API_BASE}/api/query`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ question, history }),
          signal: controller.signal,
        });
        if (standardRes.status === 422) {
          throw new Error("Please enter a question between 3 and 1000 characters.");
        }
        if (!standardRes.ok) throw new Error(`Server error (${standardRes.status})`);
        const data = await standardRes.json();
        setMessages((prev) => [
          ...prev,
          {
            role: "assistant",
            content: data.answer,
            sources: data.sources,
            searchQuery: data.search_query,
            timing: data.timing,
            id: genId(),
          },
        ]);
      }
    } catch (err) {
      if (err.name === "AbortError") return;
      setMessages((prev) => [
        ...prev.filter((m) => m.id !== assistantMsgId),
        {
          role: "assistant",
          content: `Something went wrong: ${err.message}. Please make sure the backend server is running.`,
          isError: true,
          retryQuestion: question,
          id: genId(),
        },
      ]);
    } finally {
      if (abortRef.current === controller) abortRef.current = null;
      setIsLoading(false);
      textareaRef.current?.focus();
    }
  };

  const handleKeyDown = (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      sendMessage();
    }
  };

  const handleNewChat = () => {
    setActiveChatId(null);
    setMessages([]);
    setInput("");
  };

  const handleLoadChat = (session) => {
    setActiveChatId(session.id);
    setMessages(session.messages);
    setInput("");
  };

  const handleDeleteChat = (e, sessionId) => {
    e.stopPropagation();
    setChatSessions((prev) => prev.filter((s) => s.id !== sessionId));
    if (activeChatId === sessionId) {
      setActiveChatId(null);
      setMessages([]);
    }
  };

  const isEmpty = messages.length === 0;

  return (
    <div className={styles.app}>
      {/* ── Sidebar ──────────────────────────────────────────── */}
      <aside className={styles.sidebar}>
        <button className={styles.newChatBtn} type="button" onClick={handleNewChat}>
          <PlusIcon /> New chat
        </button>

        <div className={styles.sidebarNav}>
          <div className={styles.navSection}>
            <span className={styles.navLabel}>Recent</span>
            {chatSessions.map((session) => (
              <div
                key={session.id}
                className={`${styles.navItem} ${session.id === activeChatId ? styles.navItemActive : ""}`}
                onClick={() => handleLoadChat(session)}
              >
                <ChatBubbleIcon />
                <span className={styles.navText}>
                  {session.title}
                </span>
                <button
                  className={styles.deleteBtn}
                  type="button"
                  onClick={(e) => handleDeleteChat(e, session.id)}
                  title="Delete chat"
                  aria-label="Delete chat"
                >
                  <TrashIcon />
                </button>
              </div>
            ))}
            {chatSessions.length === 0 && (
              <div className={styles.navEmpty}>No conversations yet</div>
            )}
          </div>
        </div>

        <div className={styles.sidebarFooter}>
          <div className={styles.footerItem}>
            <Image src="/lpu-logo.webp" alt="LPU" width={20} height={20} />
            <span>LPUAssist v1.0</span>
          </div>
        </div>
      </aside>

      {/* ── Main ─────────────────────────────────────────────── */}
      <main className={styles.main}>
        {/* Header */}
        <header className={styles.header}>
          <span className={styles.modelName}>LPUAssist</span>
        </header>

        {/* Chat Area */}
        <div className={styles.chatArea}>
          {isEmpty ? (
            <div className={styles.empty}>
              <div className={styles.emptyLogo}>
                <Image src="/lpu-logo.webp" alt="LPU Logo" width={64} height={64} priority />
              </div>
              <h1 className={styles.emptyTitle}>What can I help with?</h1>
              <div className={styles.suggestions}>
                {SUGGESTIONS.map((s) => (
                  <button key={s} className={styles.chip} onClick={() => sendMessage(s)}>
                    {s}
                  </button>
                ))}
              </div>
            </div>
          ) : (
            <div className={styles.messages}>
              {messages.map((msg) => (
                <div key={msg.id} className={`${styles.msgRow} ${msg.role === "user" ? styles.msgRowUser : ""}`}>
                  {msg.role === "assistant" && (
                    <div className={styles.avatar}>
                      <Image src="/lpu-logo.webp" alt="LPU" width={28} height={28} />
                    </div>
                  )}
                  <div className={`${styles.msgContent} ${msg.role === "user" ? styles.msgContentUser : ""}`}>
                    {msg.role === "assistant" && <div className={styles.msgLabel}>LPUAssist</div>}
                    {msg.searchQuery && (
                      <div className={styles.contextPill} title="Follow-up contextualized for document search">
                        🔍 <span>Understood as: <em>&ldquo;{msg.searchQuery}&rdquo;</em></span>
                      </div>
                    )}
                    <div className={`${styles.msgText} ${msg.isError ? styles.msgError : ""}`}>
                      <FormattedText text={msg.content} />
                      {msg.isStreaming && <span className={styles.cursor} />}
                    </div>
                    {msg.isError && msg.retryQuestion && (
                      <button
                        type="button"
                        className={styles.retryBtn}
                        onClick={() => sendMessage(msg.retryQuestion)}
                      >
                        ↻ Retry
                      </button>
                    )}
                    {msg.sources && msg.sources.length > 0 && (
                      <div className={styles.srcRow}>
                        {msg.sources.map((s) => (
                          <span key={s} className={styles.srcBadge} title={s}>
                            📄 {s.split("/").pop().replace(/\.(pdf|docx|txt|md)$/i, "")}
                          </span>
                        ))}
                        {msg.timing?.total && (
                          <span className={styles.timingBadge} title="End-to-end response time">
                            ⚡ {msg.timing.total}s
                          </span>
                        )}
                      </div>
                    )}
                  </div>
                </div>
              ))}
              {isLoading && !messages.some((m) => m.isStreaming && m.content) && (
                <div className={styles.msgRow}>
                  <div className={styles.avatar}>
                    <Image src="/lpu-logo.webp" alt="LPU" width={28} height={28} />
                  </div>
                  <div className={styles.msgContent}>
                    <div className={styles.msgLabel}>LPUAssist</div>
                    <div className={styles.thinking}>
                      <div className={styles.dot} />
                      <div className={styles.dot} />
                      <div className={styles.dot} />
                    </div>
                  </div>
                </div>
              )}
              <div ref={messagesEndRef} />
            </div>
          )}
        </div>

        {/* Input Bar */}
        <div className={styles.inputBar}>
          <div className={styles.inputBox}>
            <textarea
              ref={textareaRef}
              className={styles.textarea}
              value={input}
              onChange={(e) => setInput(e.target.value)}
              onKeyDown={handleKeyDown}
              placeholder="Ask LPUAssist anything..."
              rows={1}
              disabled={isLoading}
            />
            <button
              className={styles.sendBtn}
              type="button"
              onClick={() => sendMessage()}
              disabled={!input.trim() || isLoading}
              aria-label="Send message"
            >
              {isLoading ? (
                <div className={styles.spinner} />
              ) : (
                <ArrowUpIcon />
              )}
            </button>
          </div>
          <p className={styles.disclaimer}>
            LPUAssist retrieves answers from official university documents. Always verify critical information.
          </p>
        </div>
      </main>
    </div>
  );
}

/* ── Text Formatter ──────────────────────────────────────────────── */

// Render inline **bold** spans and [Document.pdf, Page X] citation badges.
function renderInline(text) {
  if (!text) return null;
  // Match bold or citations: [DocName.pdf, Page X] or [DocName.pdf]
  const regex = /(\*\*.*?\*\*|\[[^\]\n]+?\.(?:pdf|txt|docx|md)[^\]]*\])/gi;
  const parts = text.split(regex);
  return parts.map((part, i) => {
    if (!part) return null;
    if (part.startsWith("**") && part.endsWith("**") && part.length >= 4) {
      return <strong key={i}>{part.slice(2, -2)}</strong>;
    }
    if (part.startsWith("[") && part.endsWith("]")) {
      const citeText = part.slice(1, -1).trim();
      const cleanName = citeText.split("/").pop();
      return (
        <span key={i} className={styles.inlineCitation} title="Verified Official University Document">
          📄 {cleanName}
        </span>
      );
    }
    return part;
  });
}

const isTableRow = (line) => /^\|.*\|$/.test(line.trim());
const isTableSeparator = (line) =>
  /^\|[\s:|-]+\|$/.test(line.trim()) && line.includes("-");

function parseRow(line) {
  const cells = line.trim().split("|");
  if (cells.length && cells[0].trim() === "") cells.shift();
  if (cells.length && cells[cells.length - 1].trim() === "") cells.pop();
  return cells.map((c) => c.trim());
}

function FormattedText({ text }) {
  if (!text) return null;

  // Safety net: strip any leaked <think>...</think> blocks from reasoning models
  let cleaned = text.replace(/<think>[\s\S]*?<\/think>/g, "").trim();
  cleaned = cleaned.replace(/<think>[\s\S]*$/g, "").trim();
  cleaned = cleaned.replace(/<\/?think>/g, "").trim();

  const lines = cleaned.split("\n");
  const blocks = [];
  let i = 0;
  let key = 0;

  while (i < lines.length) {
    const trimmed = lines[i].trim();

    if (!trimmed) { blocks.push(<br key={key++} />); i++; continue; }

    // Markdown table: header row followed by a separator row
    if (isTableRow(trimmed) && i + 1 < lines.length && isTableSeparator(lines[i + 1])) {
      const header = parseRow(trimmed);
      i += 2;
      const rows = [];
      while (i < lines.length && isTableRow(lines[i]) && !isTableSeparator(lines[i])) {
        rows.push(parseRow(lines[i]));
        i++;
      }
      blocks.push(
        <div key={key++} className={styles.tableWrap}>
          <table className={styles.table}>
            <thead>
              <tr>{header.map((h, hi) => <th key={hi}>{renderInline(h)}</th>)}</tr>
            </thead>
            <tbody>
              {rows.map((r, ri) => (
                <tr key={ri}>
                  {header.map((_, ci) => <td key={ci}>{renderInline(r[ci] || "")}</td>)}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      );
      continue;
    }

    // Horizontal rule
    if (trimmed === "---") { blocks.push(<hr key={key++} className={styles.hr} />); i++; continue; }

    // Grouped bullet list
    if (trimmed.startsWith("- ") || trimmed.startsWith("• ")) {
      const items = [];
      while (i < lines.length) {
        const t = lines[i].trim();
        if (t.startsWith("- ") || t.startsWith("• ")) { items.push(t.slice(2)); i++; }
        else break;
      }
      blocks.push(
        <ul key={key++} className={styles.ul}>
          {items.map((it, ii) => (
            <li key={ii} className={styles.li}>{renderInline(it)}</li>
          ))}
        </ul>
      );
      continue;
    }

    // Full-line bold header (only when there is a single bold span)
    if (
      trimmed.startsWith("**") &&
      trimmed.endsWith("**") &&
      trimmed.length > 4 &&
      trimmed.indexOf("**", 2) === trimmed.length - 2
    ) {
      blocks.push(<h4 key={key++} className={styles.h4}>{trimmed.slice(2, -2)}</h4>);
      i++;
      continue;
    }

    // Italic note: *text* (single, not bold)
    if (trimmed.startsWith("*") && trimmed.endsWith("*") && !trimmed.startsWith("**")) {
      blocks.push(
        <p key={key++} className={styles.note}>{trimmed.replace(/^\*|\*$/g, "")}</p>
      );
      i++;
      continue;
    }

    // Paragraph (with inline bold)
    blocks.push(<p key={key++} className={styles.p}>{renderInline(trimmed)}</p>);
    i++;
  }

  return blocks;
}

/* ── Icons ────────────────────────────────────────────────────────── */
function PlusIcon() {
  return <svg width="16" height="16" viewBox="0 0 24 24" fill="none"><path d="M12 5v14M5 12h14" stroke="currentColor" strokeWidth="2" strokeLinecap="round"/></svg>;
}
function ChatBubbleIcon() {
  return <svg width="16" height="16" viewBox="0 0 24 24" fill="none"><path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round"/></svg>;
}
function TrashIcon() {
  return <svg width="14" height="14" viewBox="0 0 24 24" fill="none"><path d="M3 6h18M8 6V4a2 2 0 0 1 2-2h4a2 2 0 0 1 2 2v2m3 0v14a2 2 0 0 1-2 2H7a2 2 0 0 1-2-2V6h14" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round"/></svg>;
}
function ArrowUpIcon() {
  return <svg width="18" height="18" viewBox="0 0 24 24" fill="none"><path d="M12 19V5M5 12l7-7 7 7" stroke="currentColor" strokeWidth="2.5" strokeLinecap="round" strokeLinejoin="round"/></svg>;
}
