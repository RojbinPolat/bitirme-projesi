import { useMemo, useState } from "react";
import { Button } from "../components/Button";
import { Card } from "../components/Card";
import { TextField } from "../components/TextField";
import { useVerify } from "../hooks/useVerify";

function fileToBase64(file: File): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onerror = () => reject(new Error("File read failed"));
    reader.onload = () => resolve(String(reader.result));
    reader.readAsDataURL(file);
  });
}

function stripDataUrlPrefix(dataUrl: string): string {
  const idx = dataUrl.indexOf("base64,");
  if (idx === -1) return dataUrl;
  return dataUrl.slice(idx + "base64,".length);
}

export function VerifyPage() {
  const [claimedId, setClaimedId] = useState("");
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [imageBase64, setImageBase64] = useState<string | null>(null);
  const { data, isLoading, error, run, reset } = useVerify();

  const status = useMemo(() => {
    if (isLoading) return { label: "Doğrulanıyor...", tone: "info" as const };
    if (error) return { label: error, tone: "danger" as const };
    if (data?.ok) {
      return data.decision === "match"
        ? { label: "Eşleşme var", tone: "success" as const }
        : { label: "Eşleşme yok", tone: "warning" as const };
    }
    return null;
  }, [data, error, isLoading]);

  async function onPickFile(file: File) {
    const url = URL.createObjectURL(file);
    setPreviewUrl(url);
    const dataUrl = await fileToBase64(file);
    setImageBase64(stripDataUrlPrefix(dataUrl));
  }

  async function onSubmit() {
    if (!imageBase64) return;
    await run({ probeImageBase64: imageBase64, claimedId: claimedId || undefined });
  }

  function onReset() {
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    setPreviewUrl(null);
    setImageBase64(null);
    setClaimedId("");
    reset();
  }

  return (
    <div style={{ display: "grid", gap: 16 }}>
      <Card>
        <div style={{ display: "flex", justifyContent: "space-between", gap: 12 }}>
          <div>
            <div style={{ fontSize: 18, fontWeight: 800, color: "white" }}>
              Person Verification
            </div>
            <div style={{ fontSize: 12, color: "rgba(255,255,255,0.7)", marginTop: 4 }}>
              Fotoğraf yükle ve doğrulama isteği gönder.
            </div>
          </div>
          <div style={{ display: "flex", gap: 10, alignItems: "center" }}>
            <Button variant="ghost" onClick={onReset} disabled={isLoading}>
              Sıfırla
            </Button>
            <Button onClick={onSubmit} disabled={isLoading || !imageBase64}>
              Doğrula
            </Button>
          </div>
        </div>
      </Card>

      <div style={{ display: "grid", gap: 16, gridTemplateColumns: "1.2fr 0.8fr" }}>
        <Card>
          <div style={{ display: "grid", gap: 12 }}>
            <TextField
              label="Claimed ID (opsiyonel)"
              placeholder="örn: 221504035"
              value={claimedId}
              onChange={(e) => setClaimedId(e.target.value)}
              disabled={isLoading}
            />

            <label style={{ display: "grid", gap: 6 }}>
              <span style={{ color: "rgba(255,255,255,0.85)", fontSize: 12 }}>
                Fotoğraf
              </span>
              <input
                type="file"
                accept="image/*"
                disabled={isLoading}
                onChange={(e) => {
                  const f = e.target.files?.[0];
                  if (f) void onPickFile(f);
                }}
              />
            </label>

            {previewUrl ? (
              <img
                src={previewUrl}
                alt="preview"
                style={{
                  width: "100%",
                  maxHeight: 360,
                  objectFit: "contain",
                  borderRadius: 12,
                  border: "1px solid rgba(255,255,255,0.12)",
                  background: "rgba(0,0,0,0.25)",
                }}
              />
            ) : (
              <div
                style={{
                  height: 220,
                  borderRadius: 12,
                  border: "1px dashed rgba(255,255,255,0.18)",
                  display: "grid",
                  placeItems: "center",
                  color: "rgba(255,255,255,0.7)",
                }}
              >
                Önizleme yok
              </div>
            )}
          </div>
        </Card>

        <Card>
          <div style={{ display: "grid", gap: 12 }}>
            <div style={{ fontSize: 14, fontWeight: 800, color: "white" }}>Sonuç</div>
            {status ? (
              <div
                style={{
                  padding: 12,
                  borderRadius: 12,
                  border: "1px solid rgba(255,255,255,0.12)",
                  background:
                    status.tone === "success"
                      ? "rgba(34,197,94,0.15)"
                      : status.tone === "warning"
                        ? "rgba(234,179,8,0.15)"
                        : status.tone === "danger"
                          ? "rgba(239,68,68,0.15)"
                          : "rgba(59,130,246,0.15)",
                  color: "white",
                }}
              >
                {status.label}
              </div>
            ) : (
              <div style={{ color: "rgba(255,255,255,0.7)" }}>
                Henüz doğrulama yapılmadı.
              </div>
            )}

            {data?.ok ? (
              <div style={{ display: "grid", gap: 8, color: "rgba(255,255,255,0.9)" }}>
                <div>
                  <span style={{ color: "rgba(255,255,255,0.7)" }}>Decision:</span>{" "}
                  <b>{data.decision}</b>
                </div>
                <div>
                  <span style={{ color: "rgba(255,255,255,0.7)" }}>Similarity:</span>{" "}
                  <b>{Math.round(data.similarity * 1000) / 10}%</b>
                </div>
                {data.message ? (
                  <div style={{ color: "rgba(255,255,255,0.75)", fontSize: 12 }}>
                    {data.message}
                  </div>
                ) : null}
              </div>
            ) : null}
          </div>
        </Card>
      </div>
    </div>
  );
}

