import type { InputHTMLAttributes } from "react";

type Props = InputHTMLAttributes<HTMLInputElement> & {
  label: string;
};

export function TextField({ label, ...rest }: Props) {
  return (
    <label style={{ display: "grid", gap: 6 }}>
      <span style={{ color: "rgba(255,255,255,0.85)", fontSize: 12 }}>{label}</span>
      <input
        {...rest}
        style={{
          height: 40,
          borderRadius: 10,
          padding: "0 12px",
          border: "1px solid rgba(255,255,255,0.14)",
          background: "rgba(0,0,0,0.25)",
          color: "white",
          outline: "none",
        }}
      />
    </label>
  );
}

