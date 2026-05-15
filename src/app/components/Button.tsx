import type { ButtonHTMLAttributes, CSSProperties, PropsWithChildren } from "react";

type Props = PropsWithChildren<
  ButtonHTMLAttributes<HTMLButtonElement> & {
    variant?: "primary" | "ghost";
  }
>;

export function Button({ variant = "primary", children, ...rest }: Props) {
  const base: CSSProperties = {
    borderRadius: 10,
    padding: "10px 14px",
    border: "1px solid rgba(255,255,255,0.14)",
    cursor: "pointer",
    fontWeight: 600,
  };

  const primary: CSSProperties = {
    background: "linear-gradient(135deg, #7c3aed, #2563eb)",
    color: "white",
  };

  const ghost: CSSProperties = {
    background: "transparent",
    color: "white",
  };

  return (
    <button style={{ ...base, ...(variant === "primary" ? primary : ghost) }} {...rest}>
      {children}
    </button>
  );
}

