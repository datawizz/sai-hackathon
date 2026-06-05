use std::net::SocketAddr;
use std::time::Duration;

use clap::{Parser, Subcommand, ValueEnum};
use futures_util::StreamExt;
use iroh::{
    endpoint::{Connection, ConnectionType},
    protocol::Router,
    Endpoint, EndpointAddr, EndpointId, RelayMode, RelayUrl, SecretKey, TransportAddr, Watcher,
};
use iroh_gossip::{net::Gossip, proto::TopicId};
use n0_error::{Result, StdResultExt};
use tokio::io::{AsyncBufReadExt, BufReader};

const ALPN: &[u8] = b"iroh-demo/chat/0";

#[derive(Parser)]
#[command(name = "iroh-demo")]
struct Cli {
    #[command(subcommand)]
    command: Command,

    /// Network mode (for listen/connect commands)
    #[arg(long, default_value = "default", global = true)]
    mode: NetworkMode,
}

#[derive(Clone, ValueEnum)]
enum NetworkMode {
    /// Use default n0 relay servers
    Default,
    /// Disable relays (direct UDP only)
    Disabled,
}

#[derive(Subcommand)]
enum Command {
    /// Start a listening endpoint (1-to-1 chat)
    Listen,
    /// Connect to a remote endpoint (1-to-1 chat)
    ///
    /// Only --endpoint-id is required: addresses and the relay are resolved
    /// automatically via discovery. --addrs / --relay-url are optional hints
    /// (useful on a LAN or with --mode disabled).
    Connect {
        #[arg(long)]
        endpoint_id: EndpointId,
        /// Optional direct address hints (space-separated)
        #[arg(long, value_delimiter = ' ')]
        addrs: Vec<SocketAddr>,
        /// Optional relay URL hint
        #[arg(long)]
        relay_url: Option<RelayUrl>,
    },
    /// Join a mesh channel for multi-peer chat
    Mesh {
        /// Channel name (hashed to TopicId)
        #[arg(long)]
        channel: String,
        /// Bootstrap peer to connect to (optional for first peer)
        #[arg(long)]
        peer: Option<EndpointId>,
    },
}

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt::init();
    let cli = Cli::parse();

    match cli.command {
        Command::Listen => {
            let endpoint = create_endpoint(cli.mode, Some(ALPN)).await?;
            listen(endpoint).await
        }
        Command::Connect {
            endpoint_id,
            addrs,
            relay_url,
        } => {
            let endpoint = create_endpoint(cli.mode, Some(ALPN)).await?;
            connect(endpoint, endpoint_id, addrs, relay_url).await
        }
        Command::Mesh { channel, peer } => run_mesh(channel, peer).await,
    }
}

async fn create_endpoint(mode: NetworkMode, alpn: Option<&[u8]>) -> Result<Endpoint> {
    let relay_mode = match mode {
        NetworkMode::Default => RelayMode::Default,
        NetworkMode::Disabled => RelayMode::Disabled,
    };

    let secret_key = SecretKey::generate(&mut rand::rng());
    let mut builder = Endpoint::builder()
        .secret_key(secret_key)
        .relay_mode(relay_mode);

    if let Some(alpn) = alpn {
        builder = builder.alpns(vec![alpn.to_vec()]);
    }

    builder.bind().await.anyerr()
}

// =============================================================================
// MESH NETWORK (Multi-peer gossip)
// =============================================================================

async fn run_mesh(channel: String, bootstrap_peer: Option<EndpointId>) -> Result<()> {
    let secret_key = SecretKey::generate(&mut rand::rng());
    let endpoint = Endpoint::builder()
        .secret_key(secret_key)
        .relay_mode(RelayMode::Default)
        .bind()
        .await
        .anyerr()?;

    endpoint.online().await;
    let my_id = endpoint.id();
    println!("Your Endpoint ID: {my_id}");

    // Create gossip handler (not async)
    let gossip = Gossip::builder().spawn(endpoint.clone());

    // Register gossip with router for incoming connections
    let router = Router::builder(endpoint.clone())
        .accept(iroh_gossip::ALPN, gossip.clone())
        .spawn();

    // Hash channel name to TopicId
    let topic_id = {
        let hash = blake3::hash(channel.as_bytes());
        TopicId::from_bytes(*hash.as_bytes())
    };
    println!("Joined channel: {channel}");

    // Bootstrap peers (empty if we're first)
    let bootstrap: Vec<EndpointId> = bootstrap_peer.into_iter().collect();

    if bootstrap.is_empty() {
        println!("\nYou are the first peer. Others can join with:");
        println!("  cargo run -p iroh-demo -- mesh --channel \"{channel}\" --peer {my_id}");
    }

    // Subscribe to topic
    let (sender, mut receiver) = gossip.subscribe(topic_id, bootstrap).await?.split();

    // Wait for peers (if we have bootstrap)
    if bootstrap_peer.is_some() {
        println!("Connecting to mesh...");
        receiver.joined().await?;
        println!("Connected!");
    }

    println!("\nType messages and press Enter. Ctrl+C to quit.\n");

    // Spawn stdin reader task
    tokio::spawn(async move {
        let mut stdin = BufReader::new(tokio::io::stdin());
        let mut line = String::new();
        loop {
            line.clear();
            if stdin.read_line(&mut line).await.unwrap_or(0) == 0 {
                break;
            }
            let msg = line.trim();
            if !msg.is_empty() {
                let _ = sender.broadcast(msg.as_bytes().to_vec().into()).await;
            }
        }
    });

    // Receive messages from mesh
    while let Some(event) = receiver.next().await {
        use iroh_gossip::api::Event;
        match event? {
            Event::Received(msg) => {
                let content = String::from_utf8_lossy(&msg.content);
                let from = msg.delivered_from;
                println!("< [{from}]: {content}");
            }
            Event::NeighborUp(id) => {
                println!("+ Peer joined: {id}");
            }
            Event::NeighborDown(id) => {
                println!("- Peer left: {id}");
            }
            Event::Lagged => {
                eprintln!("warning: lagged behind on gossip events");
            }
        }
    }

    router.shutdown().await.anyerr()?;
    Ok(())
}

// =============================================================================
// 1-TO-1 CHAT (Listen/Connect)
// =============================================================================

async fn listen(endpoint: Endpoint) -> Result<()> {
    endpoint.online().await;
    let addr = endpoint.addr();
    let me = endpoint.id();

    println!("Endpoint ID: {me}");
    let local_addrs: Vec<_> = addr.ip_addrs().map(|a| a.to_string()).collect();

    // Discovery publishes this endpoint's addresses keyed by its EndpointId, so
    // peers only need the ID to connect from anywhere.
    println!("\nConnect from anywhere with:\n  cargo run -p iroh-demo -- connect --endpoint-id {me}");

    // Informational only — not required to connect (LAN / --mode disabled fallback).
    println!("\n(LAN/offline fallback) direct addrs: {}", local_addrs.join(" "));
    if let Some(relay) = addr.relay_urls().next() {
        println!("(LAN/offline fallback) relay URL: {relay}");
    }

    println!("\nWaiting for connections...");
    while let Some(incoming) = endpoint.accept().await {
        let accepting = match incoming.accept() {
            Ok(a) => a,
            Err(e) => {
                eprintln!("accept error: {e:#}");
                continue;
            }
        };
        let conn = match accepting.await {
            Ok(c) => c,
            Err(e) => {
                eprintln!("handshake error: {e:#}");
                continue;
            }
        };
        let remote = conn.remote_id();
        println!("Connected to: {remote}");
        spawn_conn_type_watcher(endpoint.clone(), remote);
        println!("Type messages and press Enter to send. Ctrl+C to quit.\n");

        if let Err(e) = run_chat_listener(conn).await {
            eprintln!("chat error: {e:#}");
        }
        println!("Connection closed. Waiting for new connections...");
    }
    Ok(())
}

async fn connect(
    endpoint: Endpoint,
    endpoint_id: EndpointId,
    addrs: Vec<SocketAddr>,
    relay_url: Option<RelayUrl>,
) -> Result<()> {
    endpoint.online().await;

    // With no hints, connect by EndpointId alone and let discovery resolve the
    // peer's addresses + relay. Hints (if given) are added as extra dial targets.
    let hints: Vec<TransportAddr> = addrs
        .into_iter()
        .map(TransportAddr::Ip)
        .chain(relay_url.into_iter().map(TransportAddr::Relay))
        .collect();
    let addr = EndpointAddr::from_parts(endpoint_id, hints);

    println!("Connecting to {endpoint_id}...");
    let conn = match tokio::time::timeout(Duration::from_secs(30), endpoint.connect(addr, ALPN))
        .await
    {
        Ok(Ok(conn)) => conn,
        Ok(Err(e)) => {
            eprintln!("Failed to connect: {e:#}");
            eprintln!(
                "Hint: make sure the peer is running `listen`. Re-run with \
                 RUST_LOG=iroh=debug for path-level logs."
            );
            endpoint.close().await;
            return Err(e.into());
        }
        Err(_) => {
            eprintln!(
                "Timed out after 30s connecting to {endpoint_id}.\n\
                 The peer may be offline, or hasn't published to discovery yet \
                 (give `listen` a few seconds after startup).\n\
                 Re-run with RUST_LOG=iroh=debug for path-level logs."
            );
            endpoint.close().await;
            return Err("connect timed out".into());
        }
    };
    println!("Connected!");
    spawn_conn_type_watcher(endpoint.clone(), endpoint_id);
    println!("Type messages and press Enter to send. Ctrl+C to quit.\n");

    run_chat_connector(conn).await?;
    endpoint.close().await;
    Ok(())
}

/// Spawns a background task that logs the connection path to `remote` and reports
/// when it upgrades from a relayed path to a direct (hole-punched) one.
fn spawn_conn_type_watcher(endpoint: Endpoint, remote: EndpointId) {
    let Some(watcher) = endpoint.conn_type(remote) else {
        return;
    };
    tokio::spawn(async move {
        let mut stream = watcher.stream();
        while let Some(conn_type) = stream.next().await {
            match conn_type {
                ConnectionType::Direct(addr) => {
                    println!("✅ direct path established (hole punched): {addr}");
                }
                ConnectionType::Mixed(addr, relay) => {
                    println!("✅ direct path established (hole punched): {addr} (relay backup: {relay})");
                }
                ConnectionType::Relay(relay) => {
                    println!("… path: relay({relay}) — trying to upgrade to direct");
                }
                ConnectionType::None => {}
            }
        }
    });
}

async fn run_chat_connector(conn: Connection) -> Result<()> {
    let (send, recv) = conn.open_bi().await.anyerr()?;
    run_chat_loop(send, recv).await
}

async fn run_chat_listener(conn: Connection) -> Result<()> {
    let (send, recv) = conn.accept_bi().await.anyerr()?;
    run_chat_loop(send, recv).await
}

async fn run_chat_loop(
    mut send: iroh::endpoint::SendStream,
    mut recv: iroh::endpoint::RecvStream,
) -> Result<()> {
    let mut stdin = BufReader::new(tokio::io::stdin());
    let mut recv_buf = vec![0u8; 4096];
    let mut line = String::new();

    loop {
        tokio::select! {
            result = stdin.read_line(&mut line) => {
                match result {
                    Ok(0) => break,
                    Ok(_) => {
                        let msg = line.trim();
                        if !msg.is_empty() {
                            send.write_all(msg.as_bytes()).await.anyerr()?;
                            send.write_all(b"\n").await.anyerr()?;
                        }
                        line.clear();
                    }
                    Err(e) => {
                        eprintln!("stdin error: {e}");
                        break;
                    }
                }
            }
            result = recv.read(&mut recv_buf) => {
                match result {
                    Ok(Some(n)) => {
                        let msg = String::from_utf8_lossy(&recv_buf[..n]);
                        print!("< {msg}");
                        if !msg.ends_with('\n') {
                            println!();
                        }
                    }
                    Ok(None) => {
                        println!("Peer disconnected.");
                        break;
                    }
                    Err(e) => {
                        eprintln!("recv error: {e}");
                        break;
                    }
                }
            }
        }
    }

    let _ = send.finish();
    Ok(())
}
