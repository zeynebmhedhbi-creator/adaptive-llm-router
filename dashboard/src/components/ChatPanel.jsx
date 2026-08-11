import React, { useEffect, useMemo, useRef, useState } from "react";
import { postChat } from "../api.js";
import chatbotLogo from "../assets/logo-chatbot.png";

/**
 * ChatPanel — ECHO, l'assistant d'explicabilité du routeur (POST /chat).
 *
 * Panneau flottant en bas à droite (déclencheur + drawer), dans le même
 * système "Dark Glassmorphism & Neon Tech" que l'Omnibar (theme.css), pas
 * en Tailwind : ce projet n'a pas Tailwind d'installé (voir package.json),
 * donc les classes CSS ici sont réelles, pas des chaînes mortes.
 *
 * Le backend attend { question: string } (models/schemas.ChatRequest) et
 * renvoie { answer, source_decision_ids, source } (voir api.postChat).
 * `source_decision_ids` est affiché comme des puces cliquables — l'admin
 * peut vérifier chaque affirmation d'ECHO dans la page Logs plutôt que de
 * lui faire confiance en aveugle (même logique de traçabilité que le
 * reste du dashboard).
 *
 * Historique multi-conversations (sidebar façon ChatGPT/Claude) : chaque
 * échange appartient à une "conversation" nommée, listée à gauche du
 * panneau. On peut en créer une nouvelle, revenir sur une ancienne pour
 * continuer la discussion, ou la supprimer. Tout est persisté en
 * localStorage, propre à ce navigateur/poste (pas de backend dédié).
 */

const SUGGESTIONS = [
  "Pourquoi les coûts ont augmenté aujourd'hui ?",
  "Résume les décisions d'hier",
  "Explique la décision #1",
];

const STORE_KEY = "echo-chat-conversations-v1";
const LEGACY_HISTORY_KEY = "echo-chat-history-v1"; // ancien format (une seule liste de messages)

function uid() {
  return `c_${Date.now()}_${Math.random().toString(36).slice(2, 8)}`;
}

function titleFromMessages(messages) {
  const firstUser = messages.find((m) => m.role === "user");
  if (!firstUser) return "Nouvelle conversation";
  const text = firstUser.content.trim().replace(/\s+/g, " ");
  return text.length > 42 ? `${text.slice(0, 42)}…` : text;
}

function makeConversation(messages = []) {
  return { id: uid(), title: titleFromMessages(messages), messages, updatedAt: Date.now() };
}

// Charge les conversations depuis localStorage, avec migration silencieuse
// de l'ancien format mono-historique s'il existe encore chez l'utilisateur.
function loadConversations() {
  try {
    const raw = localStorage.getItem(STORE_KEY);
    if (raw) {
      const parsed = JSON.parse(raw);
      if (Array.isArray(parsed) && parsed.length > 0) return parsed;
    }
  } catch {
    // stockage corrompu ou indisponible : on repart sur une base saine ci-dessous.
  }

  try {
    const legacyRaw = localStorage.getItem(LEGACY_HISTORY_KEY);
    const legacyMessages = legacyRaw ? JSON.parse(legacyRaw) : [];
    if (Array.isArray(legacyMessages) && legacyMessages.length > 0) {
      return [makeConversation(legacyMessages)];
    }
  } catch {
    // idem, on ignore et on repart à zéro.
  }

  return [];
}

function saveConversations(conversations) {
  try {
    localStorage.setItem(STORE_KEY, JSON.stringify(conversations));
  } catch {
    // quota dépassé ou stockage indisponible : on ignore silencieusement,
    // les conversations en mémoire restent fonctionnelles pour la session en cours.
  }
}

// Marque ECHO : logo mascotte du chatbot (assets/logo-chatbot.png), recadré
// sur la tête du robot uniquement (sans le texte "Adaptive Chatbot", illisible
// aux petites tailles utilisées ici) — même image partout où ECHO apparaît.
function EchoMark() {
  return <img src={chatbotLogo} alt="ECHO" className="echo-mark" />;
}

function UserMark() {
  return (
    <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
      <circle cx="12" cy="8" r="4" />
      <path d="M4 21c0-4.4 3.6-7 8-7s8 2.6 8 7" />
    </svg>
  );
}

function SidebarIcon() {
  return (
    <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
      <rect x="3" y="4" width="18" height="16" rx="2" />
      <line x1="9.5" y1="4" x2="9.5" y2="20" />
    </svg>
  );
}

function NewChatIcon() {
  return (
    <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
      <line x1="12" y1="5" x2="12" y2="19" />
      <line x1="5" y1="12" x2="19" y2="12" />
    </svg>
  );
}

function ChatMessage({ msg, onOpenDecision }) {
  const isUser = msg.role === "user";
  return (
    <div className={`chat-msg-row ${isUser ? "chat-msg-row-user" : "chat-msg-row-assistant"}`}>
      {!isUser && (
        <div className="chat-avatar chat-avatar-ai">
          <EchoMark />
        </div>
      )}
      <div className={`chat-bubble ${isUser ? "chat-bubble-user" : "chat-bubble-assistant"}`}>
        {msg.error ? (
          <span className="chat-bubble-error">{msg.content}</span>
        ) : (
          <pre className="chat-bubble-text">{msg.content}</pre>
        )}

        {msg.sourceIds && msg.sourceIds.length > 0 && (
          <div className="chat-sources">
            <span className="chat-sources-label">Sources :</span>
            {msg.sourceIds.slice(0, 12).map((id) => (
              <button key={id} className="chat-source-chip" onClick={() => onOpenDecision?.(id)} title="Voir dans Logs">
                #{id}
              </button>
            ))}
          </div>
        )}

        {msg.degraded && (
          <div className="chat-degraded-note">Modèle d'explicabilité indisponible — contexte brut affiché.</div>
        )}
      </div>
      {isUser && (
        <div className="chat-avatar chat-avatar-user">
          <UserMark />
        </div>
      )}
    </div>
  );
}

function TypingIndicator() {
  return (
    <div className="chat-msg-row chat-msg-row-assistant">
      <div className="chat-avatar chat-avatar-ai">
        <EchoMark />
      </div>
      <div className="chat-bubble chat-bubble-assistant chat-bubble-loading">
        <span className="chat-typing-dot" />
        <span className="chat-typing-dot" />
        <span className="chat-typing-dot" />
        <span className="chat-loading-label">ECHO analyse les logs…</span>
      </div>
    </div>
  );
}

function ChatSidebar({ conversations, activeId, onSelect, onDelete, onNew }) {
  const sorted = useMemo(
    () => [...conversations].sort((a, b) => b.updatedAt - a.updatedAt),
    [conversations]
  );

  return (
    <div className="chat-sidebar">
      <div className="chat-sidebar-head">
        <span className="chat-sidebar-head-label">Conversations</span>
        <button className="chat-sidebar-new" onClick={onNew} title="Nouvelle conversation" aria-label="Nouvelle conversation">
          <NewChatIcon />
        </button>
      </div>
      <div className="chat-sidebar-list">
        {sorted.length === 0 && <p className="chat-sidebar-empty">Aucune conversation pour l'instant.</p>}
        {sorted.map((c) => (
          <div
            key={c.id}
            className={`chat-sidebar-item ${c.id === activeId ? "chat-sidebar-item-active" : ""}`}
            onClick={() => onSelect(c.id)}
          >
            <span className="chat-sidebar-item-title">{c.title || "Nouvelle conversation"}</span>
            <button
              className="chat-sidebar-item-delete"
              onClick={(e) => {
                e.stopPropagation();
                onDelete(c.id);
              }}
              title="Supprimer la conversation"
              aria-label="Supprimer la conversation"
            >
              🗑
            </button>
          </div>
        ))}
      </div>
    </div>
  );
}

export default function ChatPanel({ onNavigateToDecision }) {
  const [open, setOpen] = useState(false);
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const [conversations, setConversations] = useState(loadConversations);
  const [activeId, setActiveId] = useState(() => conversations[0]?.id ?? null);
  const [input, setInput] = useState("");
  const [loading, setLoading] = useState(false);
  const scrollRef = useRef(null);
  const inputRef = useRef(null);

  const activeConversation = conversations.find((c) => c.id === activeId) ?? null;
  const messages = activeConversation?.messages ?? [];

  useEffect(() => {
    if (scrollRef.current) {
      scrollRef.current.scrollTop = scrollRef.current.scrollHeight;
    }
  }, [messages, loading]);

  useEffect(() => {
    saveConversations(conversations);
  }, [conversations]);

  useEffect(() => {
    if (open) inputRef.current?.focus();
  }, [open, activeId]);

  function updateActiveMessages(updater) {
    setConversations((prev) => {
      // Pas de conversation active : on en crée une à la volée pour le premier message.
      if (!prev.some((c) => c.id === activeId)) {
        const fresh = makeConversation([]);
        const nextMessages = updater(fresh.messages);
        setActiveId(fresh.id);
        return [...prev, { ...fresh, messages: nextMessages, title: titleFromMessages(nextMessages), updatedAt: Date.now() }];
      }

      return prev.map((c) => {
        if (c.id !== activeId) return c;
        const nextMessages = updater(c.messages);
        return { ...c, messages: nextMessages, title: titleFromMessages(nextMessages), updatedAt: Date.now() };
      });
    });
  }

  function handleNewChat() {
    const fresh = makeConversation([]);
    setConversations((prev) => [...prev, fresh]);
    setActiveId(fresh.id);
    setInput("");
    inputRef.current?.focus();
  }

  function handleSelectConversation(id) {
    setActiveId(id);
    setInput("");
  }

  function handleDeleteConversation(id) {
    setConversations((prev) => {
      const next = prev.filter((c) => c.id !== id);
      if (id === activeId) {
        setActiveId(next[0]?.id ?? null);
      }
      return next;
    });
  }

  async function send(text) {
    const question = (text ?? input).trim();
    if (!question || loading) return;

    updateActiveMessages((prev) => [...prev, { role: "user", content: question }]);
    setInput("");
    setLoading(true);

    try {
      const res = await postChat(question);
      updateActiveMessages((prev) => [
        ...prev,
        {
          role: "assistant",
          content: res.answer,
          sourceIds: res.source_decision_ids || [],
          degraded: res.source === "context_only_fallback",
        },
      ]);
    } catch (err) {
      updateActiveMessages((prev) => [
        ...prev,
        { role: "assistant", content: `Erreur : ${err.message}`, error: true },
      ]);
    } finally {
      setLoading(false);
    }
  }

  function handleSubmit(e) {
    e.preventDefault();
    send();
  }

  function handleOpenDecision(id) {
    onNavigateToDecision?.(id);
  }

  return (
    <>
      {/*
        FAB circulaire propre : icône seule + tooltip natif (title). L'ancien
        badge texte "ECHO" à côté de l'icône débordait du cercle 52x52 (texte
        coupé visuellement) — retiré. Le nom "ECHO" reste visible dans le
        titre du panneau une fois ouvert.
      */}
      <button
        className={`chat-trigger ${open ? "chat-trigger-active" : ""}`}
        onClick={() => setOpen((v) => !v)}
        title="ECHO — l'assistant qui explique les décisions de routage"
      >
        {open ? (
          <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
            <path d="M18 6L6 18M6 6l12 12" />
          </svg>
        ) : (
          <EchoMark />
        )}
      </button>

      {open && (
        <div className={`chat-panel glow-border ${sidebarOpen ? "chat-panel-wide" : ""}`}>
          <div className="chat-panel-row">
            {sidebarOpen && (
              <ChatSidebar
                conversations={conversations}
                activeId={activeId}
                onSelect={handleSelectConversation}
                onDelete={handleDeleteConversation}
                onNew={handleNewChat}
              />
            )}

            <div className="chat-panel-main">
              <div className="chat-panel-header">
                <div className="chat-panel-header-title">
                  <button
                    className={`chat-sidebar-toggle ${sidebarOpen ? "chat-sidebar-toggle-active" : ""}`}
                    onClick={() => setSidebarOpen((v) => !v)}
                    title="Historique des conversations"
                    aria-label="Basculer l'historique des conversations"
                  >
                    <SidebarIcon />
                  </button>
                  <span className="chat-panel-header-mark">
                    <EchoMark />
                  </span>
                  <div>
                    <p className="chat-panel-title">ECHO</p>
                    <p className="chat-panel-subtitle">Explique chaque décision de routage, sources à l'appui</p>
                  </div>
                </div>
                <div style={{ display: "flex", alignItems: "center", gap: 4 }}>
                  <button
                    className="modal-close"
                    onClick={handleNewChat}
                    aria-label="Nouvelle conversation"
                    title="Nouvelle conversation"
                  >
                    <NewChatIcon />
                  </button>
                  <button className="modal-close" onClick={() => setOpen(false)} aria-label="Fermer">
                    ✕
                  </button>
                </div>
              </div>

              <div className="chat-panel-body" ref={scrollRef}>
                {messages.length === 0 && (
                  <div className="chat-empty-state">
                    <p className="text-dim" style={{ fontSize: 12.5, marginBottom: 10 }}>
                      Demande-moi pourquoi un modèle a été choisi, ce qu'il en a coûté, ou ce qui
                      s'est passé sur une décision précise (ex. « #12 »).
                    </p>
                    <div className="chat-suggestions">
                      {SUGGESTIONS.map((s) => (
                        <button key={s} className="omnibar-chip" onClick={() => send(s)}>
                          {s}
                        </button>
                      ))}
                    </div>
                  </div>
                )}

                {messages.map((msg, i) => (
                  <ChatMessage key={i} msg={msg} onOpenDecision={handleOpenDecision} />
                ))}

                {loading && <TypingIndicator />}
              </div>

              <form className="chat-panel-form" onSubmit={handleSubmit}>
                <input
                  ref={inputRef}
                  type="text"
                  placeholder="Demande à ECHO — ex. « pourquoi Qwen sur la requête #12 ? »"
                  value={input}
                  onChange={(e) => setInput(e.target.value)}
                />
                <button className="btn btn-cyan" type="submit" disabled={loading || !input.trim()}>
                  Envoyer
                </button>
              </form>
            </div>
          </div>
        </div>
      )}
    </>
  );
}