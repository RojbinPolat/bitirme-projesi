import { useCallback, useEffect, useMemo, useRef, useState } from "react";

type LocalUser = {
  user_id: number;
  full_name: string;
  image_count: number;
};

type RefImageRow = { id: number; url: string };

type LogRow = {
  log_id: number;
  user_name: string;
  similarity: number;
  decision: string;
  timestamp: string;
};

const pageBg = "#0a0f1e";
const cardBg = "#0d1b2a";
const border = "1px solid rgba(148, 163, 184, 0.15)";
const textMuted = "rgba(226, 232, 240, 0.65)";
const text = "#e2e8f0";
const API_BASE = "http://localhost:5000";

/** Kare önizleme kutusu — Reference ve Test görsel alanları aynı ölçü/oran */
const previewFrame: React.CSSProperties = {
  position: "relative",
  width: 240,
  height: 240,
  maxWidth: "100%",
  aspectRatio: "1 / 1",
  margin: "0 auto",
  flexShrink: 0,
  alignSelf: "center",
  minWidth: 0,
  borderRadius: 10,
  border,
  overflow: "hidden",
  display: "flex",
  alignItems: "center",
  justifyContent: "center",
};

const previewMediaFill: React.CSSProperties = {
  position: "absolute",
  left: 0,
  top: 0,
  width: "100%",
  height: "100%",
  objectFit: "cover",
  objectPosition: "center",
};

function cardStyle(): React.CSSProperties {
  return {
    background: cardBg,
    border,
    borderRadius: 12,
    padding: 20,
    display: "flex",
    flexDirection: "column",
    gap: 14,
    minHeight: 0,
    boxShadow: "0 4px 24px rgba(0,0,0,0.25)",
  };
}

function btn(
  variant: "primary" | "danger" | "ghost" | "secondary",
): React.CSSProperties {
  const base: React.CSSProperties = {
    padding: "10px 14px",
    borderRadius: 8,
    fontWeight: 600,
    fontSize: 13,
    cursor: "pointer",
    border: "1px solid transparent",
    fontFamily: "inherit",
  };
  if (variant === "primary")
    return {
      ...base,
      background: "linear-gradient(135deg, #3b82f6, #6366f1)",
      color: "#fff",
      borderColor: "rgba(99,102,241,0.4)",
    };
  if (variant === "danger")
    return {
      ...base,
      background: "rgba(239, 68, 68, 0.15)",
      color: "#fca5a5",
      borderColor: "rgba(239, 68, 68, 0.35)",
    };
  if (variant === "secondary")
    return {
      ...base,
      background: "rgba(148, 163, 184, 0.12)",
      color: text,
      borderColor: "rgba(148, 163, 184, 0.25)",
    };
  return {
    ...base,
    background: "transparent",
    color: textMuted,
    borderColor: "rgba(148, 163, 184, 0.2)",
  };
}

async function apiJson<T>(path: string, init?: RequestInit): Promise<T> {
  let res: Response;
  try {
    res = await fetch(`${API_BASE}${path}`, init);
  } catch (e) {
    // Browser "TypeError: Failed to fetch" is usually CORS or server not running.
    throw new Error(
      `Backend unreachable (CORS/server down). Start Flask on ${API_BASE} and ensure CORS allows your Vite origin.`,
    );
  }
  if (!res.ok) {
    const text = await res.text().catch(() => "");
    try {
      const parsed = JSON.parse(text) as { error?: unknown; message?: unknown };
      const msg =
        (typeof parsed?.error === "string" && parsed.error.trim()) ||
        (typeof parsed?.message === "string" && parsed.message.trim());
      if (msg) throw new Error(msg);
    } catch {
      // ignore JSON parse errors
    }
    throw new Error(text || `Request failed (${res.status})`);
  }
  return (await res.json()) as T;
}

export function App() {
  const initialUsers: LocalUser[] = [];
  const initialLogs: LogRow[] = [];
  const activeStreamRef = useRef<MediaStream | null>(null);
  const localUsersRef = useRef<LocalUser[]>(initialUsers);

  const [localUsers, setLocalUsers] = useState<LocalUser[]>(initialUsers);
  const [selectedUserId, setSelectedUserId] = useState<string>("");
  const [logs, setLogs] = useState<LogRow[]>(initialLogs);
  const [busy, setBusy] = useState(false);
  const [toast, setToast] = useState<string | null>(null);

  const [refImageRows, setRefImageRows] = useState<RefImageRow[]>([]);
  const [refImagesLoading, setRefImagesLoading] = useState(false);
  const [selectedLogIds, setSelectedLogIds] = useState<Set<number>>(new Set());
  const selectAllLogsRef = useRef<HTMLInputElement>(null);

  const addMoreInputRef = useRef<HTMLInputElement>(null);
  const testInputRef = useRef<HTMLInputElement>(null);
  const modalFilesRef = useRef<HTMLInputElement>(null);

  const [testFile, setTestFile] = useState<File | null>(null);
  const [testPreviewUrl, setTestPreviewUrl] = useState<string | null>(null);

  const [similarity, setSimilarity] = useState<number | null>(null);
  const [decision, setDecision] = useState<string | null>(null);
  const [verifyError, setVerifyError] = useState<string | null>(null);

  const [modalOpen, setModalOpen] = useState(false);
  const [modalName, setModalName] = useState("");
  const [modalFiles, setModalFiles] = useState<File[]>([]);

  const videoRef = useRef<HTMLVideoElement>(null);
  const [cameraOn, setCameraOn] = useState(false);
  const [activeStream, setActiveStream] = useState<MediaStream | null>(null);
  const [cameraInitializing, setCameraInitializing] = useState(false);
  const [videoReady, setVideoReady] = useState(false);

  activeStreamRef.current = activeStream;
  localUsersRef.current = localUsers;

  const showToast = useCallback((msg: string) => {
    setToast(msg);
    window.setTimeout(() => setToast(null), 3200);
  }, []);

  const fetchUsers = useCallback(async () => {
    const users = await apiJson<Array<{ user_id: number; full_name: string; image_count?: number }>>("/api/users");
    const nextUsers: LocalUser[] = users.map((u) => ({
      user_id: u.user_id,
      full_name: u.full_name,
      image_count: typeof u.image_count === "number" ? u.image_count : 0,
    }));
    localUsersRef.current = nextUsers;
    setLocalUsers(nextUsers);
    return nextUsers;
  }, []);

  const fetchRefImagesForUser = useCallback(async (userId: string) => {
    if (!userId) {
      setRefImageRows([]);
      return;
    }
    const rows = await apiJson<Array<{ id: number; url: string }>>(
      `/api/users/${encodeURIComponent(userId)}/images`,
    );
    setRefImageRows(
      rows.map((r) => ({
        id: r.id,
        url: r.url.startsWith("http") ? r.url : `${API_BASE}${r.url}`,
      })),
    );
  }, []);

  useEffect(() => {
    let cancelled = false;
    (async () => {
      try {
        const serverLogs = await apiJson<LogRow[]>("/api/logs").catch(() => [] as LogRow[]);
        await fetchUsers();
        if (cancelled) return;
        setLogs(serverLogs);
      } catch (e) {
        if (cancelled) return;
        showToast(e instanceof Error ? e.message : "Could not load data from backend.");
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [showToast, fetchUsers]);

  useEffect(() => {
    let cancelled = false;
    (async () => {
      if (!selectedUserId) {
        setRefImageRows([]);
        setRefImagesLoading(false);
        return;
      }
      setRefImagesLoading(true);
      try {
        await fetchRefImagesForUser(selectedUserId);
      } catch {
        if (!cancelled) setRefImageRows([]);
      } finally {
        if (!cancelled) setRefImagesLoading(false);
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [selectedUserId, fetchRefImagesForUser]);

  useEffect(() => {
    return () => {
      if (testPreviewUrl?.startsWith("blob:")) URL.revokeObjectURL(testPreviewUrl);
    };
  }, [testPreviewUrl]);

  useEffect(() => {
    if (!cameraOn || !activeStream) return;
    const video = videoRef.current;
    if (!video) return;
    video.srcObject = activeStream;
    setVideoReady(false);
    setCameraInitializing(true);
    void video.play().catch(() => {
      showToast("Could not start video preview.");
      setCameraInitializing(false);
    });
  }, [cameraOn, activeStream, showToast]);

  const selectedUser = useMemo(
    () => localUsers.find((u) => String(u.user_id) === selectedUserId),
    [localUsers, selectedUserId],
  );

  const firstRefPreview = refImageRows[0]?.url ?? null;

  const sortedLogs = useMemo(
    () => [...logs].sort((a, b) => String(b.timestamp).localeCompare(String(a.timestamp))),
    [logs],
  );

  const allVisibleLogIdsSelected =
    sortedLogs.length > 0 && sortedLogs.every((r) => selectedLogIds.has(r.log_id));
  const someVisibleLogIdsSelected = sortedLogs.some((r) => selectedLogIds.has(r.log_id));

  useEffect(() => {
    const el = selectAllLogsRef.current;
    if (!el) return;
    el.indeterminate = someVisibleLogIdsSelected && !allVisibleLogIdsSelected;
  }, [someVisibleLogIdsSelected, allVisibleLogIdsSelected]);

  useEffect(() => {
    return () => {
      activeStreamRef.current?.getTracks().forEach((t) => t.stop());
    };
  }, []);

  function openCreateModal() {
    setModalName("");
    setModalFiles([]);
    setModalOpen(true);
  }

  function closeCreateModal() {
    setModalOpen(false);
    setModalName("");
    setModalFiles([]);
    if (modalFilesRef.current) modalFilesRef.current.value = "";
  }

  async function submitCreateUser() {
    if (!modalName.trim()) {
      showToast("Please enter a full name.");
      return;
    }
    if (modalFiles.length === 0) {
      showToast("Please select at least one image.");
      return;
    }
    setBusy(true);
    try {
      const name = modalName.trim();
      const fd = new FormData();
      fd.append("full_name", name);
      for (const f of modalFiles) fd.append("images", f);

      const created = await apiJson<{ user_id: number; full_name: string; message: string }>("/api/users", {
        method: "POST",
        body: fd,
      });

      const uid = String(created.user_id);
      setSelectedUserId(uid);
      await fetchUsers();
      await fetchRefImagesForUser(uid);
      showToast("User created.");
      closeCreateModal();
    } catch (e) {
      showToast(e instanceof Error ? e.message : "Create failed.");
    } finally {
      setBusy(false);
    }
  }

  async function addMoreReferenceImages(files: FileList | null) {
    if (!files?.length || !selectedUserId) {
      showToast("Select a user first.");
      return;
    }
    setBusy(true);
    try {
      const fd = new FormData();
      for (const f of Array.from(files)) fd.append("images", f);
      await apiJson<{ message: string }>(`/api/users/${encodeURIComponent(selectedUserId)}/images`, {
        method: "POST",
        body: fd,
      });
      await fetchUsers();
      await fetchRefImagesForUser(selectedUserId);
      showToast("Images added.");
    } catch (e) {
      showToast(e instanceof Error ? e.message : "Upload failed.");
    } finally {
      setBusy(false);
      if (addMoreInputRef.current) addMoreInputRef.current.value = "";
    }
  }

  async function removeReferencePhoto() {
    if (!selectedUserId || refImageRows.length === 0) return;
    const firstId = refImageRows[0].id;
    setBusy(true);
    try {
      await apiJson<{ message: string; deleted_id: number }>(
        `/api/users/${encodeURIComponent(selectedUserId)}/images?image_id=${encodeURIComponent(String(firstId))}`,
        { method: "DELETE" },
      );
      await fetchUsers();
      await fetchRefImagesForUser(selectedUserId);
      showToast("Reference image removed.");
    } catch (e) {
      showToast(e instanceof Error ? e.message : "Could not remove image.");
    } finally {
      setBusy(false);
    }
  }

  function removeUser() {
    if (!selectedUserId) {
      showToast("Select a user to remove.");
      return;
    }
    if (!window.confirm("Delete this user and all their data?")) return;
    const id = selectedUserId;
    setBusy(true);
    void (async () => {
      try {
        await apiJson<{ message: string }>(`/api/users/${encodeURIComponent(id)}`, { method: "DELETE" });
        const prev = localUsersRef.current;
        const next = prev.filter((u) => String(u.user_id) !== id);
        localUsersRef.current = next;
        setLocalUsers(next);
        setSelectedUserId("");
        setRefImageRows([]);
        showToast("User removed.");
      } catch (e) {
        showToast(e instanceof Error ? e.message : "Could not delete user.");
      } finally {
        setBusy(false);
      }
    })();
  }

  function toggleLogSelected(logId: number) {
    setSelectedLogIds((prev) => {
      const next = new Set(prev);
      if (next.has(logId)) next.delete(logId);
      else next.add(logId);
      return next;
    });
  }

  function toggleSelectAllLogs() {
    if (sortedLogs.length === 0) return;
    if (allVisibleLogIdsSelected) {
      setSelectedLogIds(new Set());
      return;
    }
    setSelectedLogIds(new Set(sortedLogs.map((r) => r.log_id)));
  }

  async function deleteSelectedLogs() {
    const ids = Array.from(selectedLogIds);
    if (ids.length === 0) {
      showToast("No logs selected.");
      return;
    }
    if (!window.confirm(`Delete ${ids.length} log(s)?`)) return;
    setBusy(true);
    try {
      for (const logId of ids) {
        await apiJson<{ message: string }>(`/api/logs/${encodeURIComponent(String(logId))}`, {
          method: "DELETE",
        });
      }
      setSelectedLogIds(new Set());
      const serverLogs = await apiJson<LogRow[]>("/api/logs").catch(() => [] as LogRow[]);
      setLogs(serverLogs);
      showToast("Selected logs deleted.");
    } catch (e) {
      showToast(e instanceof Error ? e.message : "Could not delete logs.");
    } finally {
      setBusy(false);
    }
  }

  function setTestImage(file: File | null) {
    if (testPreviewUrl?.startsWith("blob:")) URL.revokeObjectURL(testPreviewUrl);
    setTestPreviewUrl(null);
    setTestFile(null);
    if (file) {
      setTestFile(file);
      setTestPreviewUrl(URL.createObjectURL(file));
    }
  }

  function markVideoReadyFromEl(video: HTMLVideoElement) {
    if (video.videoWidth > 0 && video.videoHeight > 0) {
      setVideoReady(true);
      setCameraInitializing(false);
    }
  }

  async function startCamera() {
    activeStreamRef.current?.getTracks().forEach((t) => t.stop());
    setActiveStream(null);
    setVideoReady(false);
    setCameraInitializing(true);
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: "user" },
        audio: false,
      });
      setActiveStream(stream);
      setCameraOn(true);
    } catch {
      setCameraInitializing(false);
      setCameraOn(false);
      setActiveStream(null);
      showToast("Camera access denied or unavailable.");
    }
  }

  function stopCamera() {
    activeStreamRef.current?.getTracks().forEach((t) => t.stop());
    setActiveStream(null);
    if (videoRef.current) {
      videoRef.current.srcObject = null;
    }
    setCameraOn(false);
    setVideoReady(false);
    setCameraInitializing(false);
  }

  async function captureSelfie() {
    const video = videoRef.current;
    if (!video || !activeStream) {
      showToast("Start the camera first.");
      return;
    }
    if (!videoReady || video.videoWidth === 0 || video.videoHeight === 0) {
      showToast("Video not ready yet.");
      return;
    }
    const w = video.videoWidth;
    const h = video.videoHeight;
    const canvas = document.createElement("canvas");
    canvas.width = w;
    canvas.height = h;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.drawImage(video, 0, 0);
    const blob = await new Promise<Blob | null>((res) =>
      canvas.toBlob((b) => res(b), "image/jpeg", 0.92),
    );
    stopCamera();
    if (!blob) {
      showToast("Could not capture image.");
      return;
    }
    const file = new File([blob], "selfie.jpg", { type: "image/jpeg" });
    setTestImage(file);
  }

  async function runVerify() {
    setVerifyError(null);
    setSimilarity(null);
    setDecision(null);
    if (!selectedUserId) {
      setVerifyError("Select a user.");
      return;
    }
    if (!testFile) {
      setVerifyError("Add a test image (upload or selfie).");
      return;
    }
    setBusy(true);
    try {
      const fd = new FormData();
      fd.append("user_id", selectedUserId);
      fd.append("test_image", testFile);

      const out = await apiJson<{ similarity: number; match: boolean; decision: string }>("/api/verify", {
        method: "POST",
        body: fd,
      });

      setSimilarity(out.similarity);
      setDecision(out.decision);

      // Refresh real logs from backend (no mock/local rows).
      const serverLogs = await apiJson<LogRow[]>("/api/logs").catch(() => [] as LogRow[]);
      setLogs(serverLogs);
    } catch (e) {
      setVerifyError(e instanceof Error ? e.message : "Verification failed.");
    } finally {
      setBusy(false);
    }
  }

  function resetFlow() {
    setVerifyError(null);
    setSimilarity(null);
    setDecision(null);
    setTestImage(null);
    stopCamera();
    if (testInputRef.current) testInputRef.current.value = "";
  }

  return (
    <div
      style={{
        minHeight: "100vh",
        background: pageBg,
        color: text,
        fontFamily: "'Segoe UI', system-ui, sans-serif",
        padding: "24px 20px 40px",
      }}
    >
      {toast ? (
        <div
          role="status"
          style={{
            position: "fixed",
            bottom: 24,
            left: "50%",
            transform: "translateX(-50%)",
            background: "#1e293b",
            color: text,
            padding: "12px 20px",
            borderRadius: 10,
            border,
            zIndex: 200,
            fontSize: 14,
          }}
        >
          {toast}
        </div>
      ) : null}

      <div style={{ maxWidth: 1280, margin: "0 auto" }}>
        <header style={{ marginBottom: 24 }}>
          <h1 style={{ margin: 0, fontSize: 22, fontWeight: 700, letterSpacing: "-0.02em" }}>
            Face Verification
          </h1>
          <p style={{ margin: "8px 0 0", color: textMuted, fontSize: 14 }}>
            Users and logs are loaded from your local backend.
          </p>
        </header>

        <div
          style={{
            display: "grid",
            gridTemplateColumns: "repeat(auto-fit, minmax(300px, 1fr))",
            gap: 18,
            alignItems: "stretch",
          }}
        >
          <section style={cardStyle()}>
            <h2 style={{ margin: 0, fontSize: 15, fontWeight: 700, color: text }}>
              Reference Images
            </h2>
            <label style={{ display: "grid", gap: 6, fontSize: 12, color: textMuted }}>
              User
              <select
                value={selectedUserId}
                onChange={(e) => setSelectedUserId(e.target.value)}
                disabled={busy}
                style={{
                  padding: "10px 12px",
                  borderRadius: 8,
                  border,
                  background: "rgba(15, 23, 42, 0.6)",
                  color: text,
                  fontSize: 14,
                }}
              >
                <option value="">Select a user</option>
                {localUsers.map((u) => (
                  <option key={u.user_id} value={String(u.user_id)}>
                    {u.full_name} ({u.image_count} img)
                  </option>
                ))}
              </select>
            </label>

            <div
              style={{
                ...previewFrame,
                background: "rgba(0,0,0,0.2)",
              }}
            >
              {firstRefPreview ? (
                <img
                  src={firstRefPreview}
                  alt="Reference preview"
                  style={{ ...previewMediaFill }}
                />
              ) : (
                <span style={{ color: textMuted, fontSize: 13, textAlign: "center", padding: 16 }}>
                  {!selectedUser
                    ? "Select a user or create one to see reference images."
                    : refImagesLoading
                      ? "Loading reference image…"
                      : "No reference images"}
                </span>
              )}
            </div>

            <input
              ref={addMoreInputRef}
              type="file"
              accept="image/*"
              multiple
              hidden
              onChange={(e) => void addMoreReferenceImages(e.target.files)}
            />
            <div style={{ display: "flex", flexWrap: "wrap", gap: 8 }}>
              <button type="button" style={btn("primary")} onClick={openCreateModal} disabled={busy}>
                Create New User
              </button>
              {selectedUserId ? (
                <button
                  type="button"
                  style={btn("secondary")}
                  onClick={() => addMoreInputRef.current?.click()}
                  disabled={busy}
                >
                  Add Image
                </button>
              ) : null}
              {firstRefPreview ? (
                <button
                  type="button"
                  style={btn("ghost")}
                  onClick={() => void removeReferencePhoto()}
                  disabled={busy || !selectedUserId}
                >
                  Remove Photo
                </button>
              ) : null}
              <button
                type="button"
                style={btn("danger")}
                onClick={removeUser}
                disabled={busy || !selectedUserId}
              >
                Remove User
              </button>
            </div>
          </section>

          <section style={cardStyle()}>
            <h2 style={{ margin: 0, fontSize: 15, fontWeight: 700 }}>Test Image</h2>
            <div
              style={{
                ...previewFrame,
                background: "rgba(0,0,0,0.25)",
              }}
            >
              {cameraOn ? (
                <>
                  <video
                    ref={videoRef}
                    autoPlay
                    playsInline
                    muted
                    style={{ ...previewMediaFill }}
                    onLoadedMetadata={(e) => markVideoReadyFromEl(e.currentTarget)}
                    onCanPlay={(e) => markVideoReadyFromEl(e.currentTarget)}
                    onPlaying={(e) => markVideoReadyFromEl(e.currentTarget)}
                  />
                  {cameraInitializing && !videoReady ? (
                    <div
                      style={{
                        position: "absolute",
                        inset: 0,
                        display: "flex",
                        flexDirection: "column",
                        alignItems: "center",
                        justifyContent: "center",
                        gap: 10,
                        background: "rgba(10, 15, 30, 0.72)",
                        color: text,
                        fontSize: 13,
                      }}
                    >
                      <span
                        aria-hidden
                        style={{
                          width: 36,
                          height: 36,
                          border: "3px solid rgba(148,163,184,0.25)",
                          borderTopColor: "#60a5fa",
                          borderRadius: "50%",
                          animation: "app-spin 0.85s linear infinite",
                        }}
                      />
                      Starting camera…
                    </div>
                  ) : null}
                </>
              ) : testPreviewUrl ? (
                <img
                  src={testPreviewUrl}
                  alt="Test preview"
                  style={{ ...previewMediaFill }}
                />
              ) : (
                <span style={{ color: textMuted, fontSize: 13 }}>No test image</span>
              )}
            </div>
            <style>{`@keyframes app-spin { to { transform: rotate(360deg); } }`}</style>
            <input
              ref={testInputRef}
              type="file"
              accept="image/*"
              hidden
              onChange={(e) => {
                const f = e.target.files?.[0];
                if (f) setTestImage(f);
              }}
            />
            <div style={{ display: "flex", flexWrap: "wrap", gap: 8 }}>
              {!cameraOn ? (
                <button
                  type="button"
                  style={btn("secondary")}
                  onClick={() => void startCamera()}
                  disabled={busy || cameraInitializing}
                >
                  Capture Selfie
                </button>
              ) : (
                <button
                  type="button"
                  style={btn("primary")}
                  onClick={() => void captureSelfie()}
                  disabled={busy || !videoReady || cameraInitializing}
                >
                  Take Photo
                </button>
              )}
              {cameraOn ? (
                <button type="button" style={btn("ghost")} onClick={stopCamera} disabled={busy}>
                  Cancel Camera
                </button>
              ) : null}
              <button
                type="button"
                style={btn("secondary")}
                onClick={() => testInputRef.current?.click()}
                disabled={busy}
              >
                Upload Test Image
              </button>
              <button
                type="button"
                style={btn("ghost")}
                onClick={() => {
                  stopCamera();
                  setTestImage(null);
                  if (testInputRef.current) testInputRef.current.value = "";
                }}
                disabled={busy || (!testFile && !cameraOn)}
              >
                Remove Photo
              </button>
            </div>
          </section>

          <section style={cardStyle()}>
            <h2 style={{ margin: 0, fontSize: 15, fontWeight: 700 }}>Result</h2>
            <div style={{ display: "grid", gap: 10 }}>
              <div>
                <div style={{ display: "flex", justifyContent: "space-between", fontSize: 12, color: textMuted, marginBottom: 6 }}>
                  <span>Similarity</span>
                  <span>{similarity != null ? `${similarity.toFixed(1)}%` : "—"}</span>
                </div>
                <div
                  style={{
                    height: 10,
                    borderRadius: 999,
                    background: "rgba(148,163,184,0.15)",
                    overflow: "hidden",
                  }}
                >
                  <div
                    style={{
                      height: "100%",
                      width: `${similarity != null ? Math.min(100, Math.max(0, similarity)) : 0}%`,
                      borderRadius: 999,
                      background:
                        decision === "MATCH"
                          ? "linear-gradient(90deg, #22c55e, #4ade80)"
                          : decision === "NO MATCH"
                            ? "linear-gradient(90deg, #ef4444, #f87171)"
                            : "linear-gradient(90deg, #3b82f6, #818cf8)",
                      transition: "width 0.35s ease",
                    }}
                  />
                </div>
              </div>
              <div>
                <div style={{ fontSize: 12, color: textMuted, marginBottom: 6 }}>Decision</div>
                <div
                  style={{
                    padding: "12px 14px",
                    borderRadius: 8,
                    border,
                    fontWeight: 700,
                    fontSize: 15,
                    letterSpacing: "0.04em",
                    textAlign: "center",
                    background:
                      decision === "MATCH"
                        ? "rgba(34, 197, 94, 0.12)"
                        : decision === "NO MATCH"
                          ? "rgba(239, 68, 68, 0.12)"
                          : "rgba(148, 163, 184, 0.08)",
                    color:
                      decision === "MATCH" ? "#86efac" : decision === "NO MATCH" ? "#fca5a5" : textMuted,
                  }}
                >
                  {decision ?? "—"}
                </div>
              </div>
              {verifyError ? (
                <div style={{ fontSize: 13, color: "#fca5a5" }}>{verifyError}</div>
              ) : null}
            </div>
            <div style={{ display: "flex", flexWrap: "wrap", gap: 8, marginTop: "auto" }}>
              <button type="button" style={btn("primary")} onClick={() => void runVerify()} disabled={busy}>
                Verify
              </button>
              <button type="button" style={btn("ghost")} onClick={resetFlow} disabled={busy}>
                Reset
              </button>
            </div>
          </section>
        </div>

        <section style={{ ...cardStyle(), marginTop: 22 }}>
          <div
            style={{
              display: "flex",
              flexWrap: "wrap",
              alignItems: "center",
              justifyContent: "space-between",
              gap: 12,
              marginBottom: 12,
            }}
          >
            <h2 style={{ margin: 0, fontSize: 15, fontWeight: 700 }}>Verification Logs</h2>
            <button
              type="button"
              style={btn("danger")}
              onClick={() => void deleteSelectedLogs()}
              disabled={busy || selectedLogIds.size === 0}
            >
              Delete Selected
            </button>
          </div>
          <div style={{ overflowX: "auto" }}>
            <table style={{ width: "100%", borderCollapse: "collapse", fontSize: 13 }}>
              <thead>
                <tr style={{ color: textMuted, textAlign: "left" }}>
                  <th style={{ padding: "10px 8px", borderBottom: border, fontWeight: 600, width: 44 }}>
                    <input
                      ref={selectAllLogsRef}
                      type="checkbox"
                      aria-label="Select all logs"
                      checked={allVisibleLogIdsSelected}
                      onChange={toggleSelectAllLogs}
                      disabled={busy || sortedLogs.length === 0}
                    />
                  </th>
                  <th style={{ padding: "10px 12px", borderBottom: border, fontWeight: 600 }}>Time</th>
                  <th style={{ padding: "10px 12px", borderBottom: border, fontWeight: 600 }}>Similarity</th>
                  <th style={{ padding: "10px 12px", borderBottom: border, fontWeight: 600 }}>Decision</th>
                </tr>
              </thead>
              <tbody>
                {sortedLogs.length === 0 ? (
                  <tr>
                    <td colSpan={4} style={{ padding: 16, color: textMuted }}>
                      No logs yet. Run a local verification above.
                    </td>
                  </tr>
                ) : (
                  sortedLogs.map((row) => (
                    <tr key={row.log_id} style={{ borderBottom: "1px solid rgba(148,163,184,0.08)" }}>
                      <td style={{ padding: "10px 8px", verticalAlign: "middle" }}>
                        <input
                          type="checkbox"
                          aria-label={`Select log ${row.log_id}`}
                          checked={selectedLogIds.has(row.log_id)}
                          onChange={() => toggleLogSelected(row.log_id)}
                          disabled={busy}
                        />
                      </td>
                      <td style={{ padding: "10px 12px", whiteSpace: "nowrap" }}>{row.timestamp}</td>
                      <td style={{ padding: "10px 12px" }}>
                        {typeof row.similarity === "number" ? `${row.similarity.toFixed(1)}%` : "—"}
                      </td>
                      <td style={{ padding: "10px 12px", fontWeight: 600 }}>{row.decision}</td>
                    </tr>
                  ))
                )}
              </tbody>
            </table>
          </div>
        </section>
      </div>

      {modalOpen ? (
        <div
          role="dialog"
          aria-modal="true"
          aria-labelledby="modal-title"
          style={{
            position: "fixed",
            inset: 0,
            background: "rgba(0,0,0,0.65)",
            display: "grid",
            placeItems: "center",
            zIndex: 100,
            padding: 20,
          }}
          onClick={(e) => {
            if (e.target === e.currentTarget) closeCreateModal();
          }}
        >
          <div
            style={{
              ...cardStyle(),
              width: "min(440px, 100%)",
              maxHeight: "90vh",
              overflow: "auto",
            }}
            onClick={(e) => e.stopPropagation()}
          >
            <h2 id="modal-title" style={{ margin: 0, fontSize: 17, fontWeight: 700 }}>
              Create New User
            </h2>
            <label style={{ display: "grid", gap: 6, fontSize: 12, color: textMuted }}>
              Full name
              <input
                value={modalName}
                onChange={(e) => setModalName(e.target.value)}
                placeholder="e.g. Jane Doe"
                disabled={busy}
                style={{
                  padding: "10px 12px",
                  borderRadius: 8,
                  border,
                  background: "rgba(15, 23, 42, 0.6)",
                  color: text,
                  fontSize: 14,
                }}
              />
            </label>
            <input
              ref={modalFilesRef}
              type="file"
              accept="image/*"
              multiple
              hidden
              onChange={(e) => {
                const list = e.target.files ? Array.from(e.target.files) : [];
                setModalFiles(list);
              }}
            />
            <div style={{ display: "grid", gap: 8 }}>
              <button
                type="button"
                style={btn("secondary")}
                onClick={() => modalFilesRef.current?.click()}
                disabled={busy}
              >
                Upload Images
              </button>
              {modalFiles.length > 0 ? (
                <span style={{ fontSize: 12, color: textMuted }}>{modalFiles.length} file(s) selected</span>
              ) : null}
            </div>
            <div style={{ display: "flex", gap: 10, justifyContent: "flex-end", marginTop: 8 }}>
              <button type="button" style={btn("ghost")} onClick={closeCreateModal} disabled={busy}>
                Cancel
              </button>
              <button type="button" style={btn("primary")} onClick={() => void submitCreateUser()} disabled={busy}>
                {busy ? "Saving…" : "Create"}
              </button>
            </div>
          </div>
        </div>
      ) : null}
    </div>
  );
}
