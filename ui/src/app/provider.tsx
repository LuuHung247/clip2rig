import { Component, type ErrorInfo, type ReactNode } from 'react';

type Props = { children: ReactNode; onError?: (error: Error, info: ErrorInfo) => void };

export class AppProvider extends Component<Props, { failed: boolean }> {
  state = { failed: false };
  static getDerivedStateFromError() { return { failed: true }; }
  componentDidCatch(error: Error, info: ErrorInfo) { this.props.onError?.(error, info); }
  render() {
    if (this.state.failed) {
      return <main className="workspace"><h1>This page cannot be shown</h1><p role="alert">Reload the page to try again.</p></main>;
    }
    return this.props.children;
  }
}
